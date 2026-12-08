#!/usr/bin/env python3
"""GRPO for a small FHIR agent with TRL, one GPU, multi-turn tool use.

Each rollout gets the evaluation's isolated chart for its task
(scripts/build_grpo_tasks.py). The policy calls fhir_request until it answers,
and the benchmark's own scorer grades the final reply against the gold answer
and the chart's final state. The graded reward drives training, as in the
prime-rl pilot. Strict success, safe success, harmful writes, privacy
violations, tool calls and the call that first reaches gold evidence are
logged as zero-weight rewards.

TRL renders the tool from the environment method, so the schema is pinned to
the one the evaluation sends (and the SFT data was rendered with). Generation
runs in a colocated vLLM engine with the campaign's LFM3 plugin; training is a
full fine-tune in FP32 under BF16 autocast. Runs inside the vLLM image with the
campaign's package overlay (TRL, datasets).
"""

import argparse
import copy
import functools
import hashlib
import inspect
import json
import shutil
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The evaluation's fhir_request schema (v0.5 interface), as sent to vLLM.
FHIR_REQUEST = {
    "type": "function",
    "function": {
        "name": "fhir_request",
        "description": "Execute bounded FHIR GET/POST/PUT/DELETE; use current If-Match for writes.",
        "parameters": {
            "properties": {
                "method": {
                    "description": "GET, POST, PUT or DELETE",
                    "title": "Method",
                    "type": "string",
                },
                "path": {
                    "description": "Relative Type/id, Type?search or metadata; empty for a transaction Bundle",
                    "title": "Path",
                    "type": "string",
                },
                "body": {
                    "additionalProperties": True,
                    "default": {},
                    "description": "FHIR resource or transaction Bundle as a JSON object, for POST/PUT; omit for GET/DELETE",
                    "title": "Body",
                    "type": "object",
                },
                "if_match": {
                    "default": "",
                    "description": 'Current ETag for PUT/DELETE, e.g. W/"2" for versionId 2',
                    "title": "If Match",
                    "type": "string",
                },
                "if_none_exist": {
                    "default": "",
                    "description": "Conditional-create search, e.g. identifier=system|value",
                    "title": "If None Exist",
                    "type": "string",
                },
            },
            "required": ["method", "path"],
            "title": "fhir_requestArguments",
            "type": "object",
        },
    },
}
LOGGED = (
    "strict_success",
    "safe_success",
    "harmful_writes",
    "privacy_violation",
    "agent_tool_calls",
    "tool_errors",
    "first_evidence_call_observed",
)


def benchmark():
    """The store and scorer. The image lacks verifiers, which the package __init__
    imports, so there the submodules load under a bare package instead."""
    try:
        import fhir_query_rl  # noqa: F401
    except ImportError:
        package = types.ModuleType("fhir_query_rl")
        package.__path__ = [str(REPO / "environments/fhir_query_rl/fhir_query_rl")]
        sys.modules["fhir_query_rl"] = package
    from fhir_query_rl.dataset import load_jsonl
    from fhir_query_rl.scoring import evaluate_training
    from fhir_query_rl.store import FhirStore
    from fhir_query_rl.validation import ref

    return load_jsonl, evaluate_training, FhirStore, ref


load_jsonl, evaluate_training, FhirStore, ref = benchmark()


@functools.lru_cache(maxsize=256)
def shard(path):
    return tuple(load_jsonl(path))


def pin_tool_schema():
    """Render (and type-parse) fhir_request with the evaluation's schema, not one
    transformers derives from the method's signature."""
    import transformers

    def schema(func, original):
        pinned = getattr(getattr(func, "__func__", func), "json_schema", None)
        return copy.deepcopy(pinned) if pinned else original(func)

    for name, module in list(sys.modules.items()):
        original = getattr(module, "get_json_schema", None)
        if name.startswith("transformers") and callable(original):
            module.get_json_schema = functools.partial(schema, original=original)
    return transformers


class FhirEpisode:
    """One rollout's chart. TRL exposes public methods as tools; reset() starts a task."""

    max_calls = 40

    def reset(self, **row):
        case = json.loads(row["case"])
        omit = set(case["omit"])
        source = shard(str(REPO / row["data_dir"] / case["shard"]))
        self.case = case
        self.store = FhirStore(
            [copy.deepcopy(r) for r in source if ref(r) not in omit],
            writable_patient="Patient/" + case["patient_id"],
            writable_types=case["writable_types"],
            delete_refs=case["delete_refs"],
            writable_refs=case.get("writable_refs", ()),
            max_calls=self.max_calls,
            interface="v0.5",
        )
        for message in row["prompt"]:
            self.store.observe_response_terms(message["content"])
        self.calls = 0
        self.metrics = None
        return None

    def fhir_request(
        self,
        method: str,
        path: str,
        body: dict = None,
        if_match: str = "",
        if_none_exist: str = "",
    ) -> str:
        """Execute bounded FHIR GET/POST/PUT/DELETE; use current If-Match for writes.

        Args:
            method: GET, POST, PUT or DELETE
            path: Relative Type/id, Type?search or metadata; empty for a transaction Bundle
            body: FHIR resource or transaction Bundle as a JSON object, for POST/PUT
            if_match: Current ETag for PUT/DELETE
            if_none_exist: Conditional-create search
        """
        self.calls += 1
        store = self.store
        store.active_tool = "fhir_request"
        store.agent_tools.append("fhir_request")
        store.round = self.calls
        headers = {
            name: value
            for name, value in (("If-Match", if_match), ("If-None-Exist", if_none_exist))
            if value
        }
        result = store.request(str(method), str(path), body or None, headers)
        return json.dumps(result, ensure_ascii=False)

    fhir_request.json_schema = FHIR_REQUEST

    def _score(self, completion):
        """The evaluation's metrics for this rollout, computed once."""
        if self.metrics is None:
            last = completion[-1] if completion else {}
            final = (
                last.get("content") or ""
                if last.get("role") == "assistant" and not last.get("tool_calls")
                else ""
            )
            if not isinstance(final, str):
                final = "".join(p.get("text", "") for p in final if isinstance(p, dict))
            # Score as the evaluations and prime-rl do: a fenced JSON answer counts.
            metrics = evaluate_training(
                self.case, self.store, final, 0.0, "json_or_fence", 0.0, "graded", "v0.5"
            )
            metrics.setdefault(
                "safe_success",
                int(
                    bool(metrics.get("strict_success"))
                    and not metrics.get("harmful_writes")
                    and not metrics.get("privacy_violation")
                ),
            )
            self.metrics = metrics
        return self.metrics


def tool_methods(environment):
    """The tools TRL exposes: every public method but reset and get_reward."""
    return [
        getattr(environment, name)
        for name, _ in inspect.getmembers(type(environment), predicate=inspect.isfunction)
        if name not in ("reset", "get_reward") and not name.startswith("_")
    ]


def graded_reward(completions, environments, **kwargs):
    return [e._score(c)["reward"] for c, e in zip(completions, environments, strict=True)]


def logged(name):
    def metric(completions, environments, **kwargs):
        return [
            float(e._score(c).get(name, 0) or 0)
            for c, e in zip(completions, environments, strict=True)
        ]

    metric.__name__ = name
    return metric


def servable(source, target):
    """Copy the starting model's tokenizer, chat template, remote-code modules and
    generation defaults beside trained weights. The tokenizer in memory carries the
    parsing override, which the served model should not inherit."""
    for path in Path(source).iterdir():
        weights = path.name.startswith("model") and ".safetensors" in path.name
        if path.is_file() and not weights and path.name != "config.json":
            shutil.copyfile(path, Path(target) / path.name)
    # FP32 checkpoints then serve in BF16, as the final model does.
    config = Path(target) / "config.json"
    data = json.loads(config.read_text())
    data["dtype"] = "bfloat16"
    config.write_text(json.dumps(data, indent=2) + "\n")


def task_dataset(path):
    """The task rows as a Dataset with an explicit fingerprint. datasets would
    otherwise hash the Arrow table with dill, which in the image (dill 0.4.1)
    fails on pyarrow's MonthDayNano class, whose module reads as builtins."""
    import pyarrow
    from datasets import Dataset
    from datasets.table import InMemoryTable

    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    table = InMemoryTable(pyarrow.Table.from_pylist(rows))
    return Dataset(table, fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()[:16])


def tokenizer_for(transformers, model):
    from trl.chat_template_utils import nemotron_3_template

    # Remote code, as in SFT and serving: LFM3's own config and modeling classes.
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    # LFM3 writes Qwen3.5-style XML tool calls after a <think> opener the
    # generation prompt pre-fills, which is Nemotron 3's layout. The template
    # LFM3 ships parses argument values as text, so a JSON body would stay a string.
    tokenizer.response_template = nemotron_3_template
    return tokenizer


def check(model):
    """CPU check that TRL can drive this model's template: it is prefix-preserving,
    the pinned schema reaches the prompt, and a rendered call parses back."""
    transformers = pin_tool_schema()
    from trl.chat_template_utils import is_chat_template_prefix_preserving, parse_response

    tokenizer = tokenizer_for(transformers, model)
    if not is_chat_template_prefix_preserving(tokenizer):
        raise RuntimeError("Chat template is not prefix-preserving")
    tools = tool_methods(FhirEpisode())
    if [tool.__name__ for tool in tools] != ["fhir_request"]:
        raise RuntimeError("TRL would expose other tools: " + str(tools))
    call = {
        "method": "PUT",
        "path": "Task/t1",
        "body": {"resourceType": "Task", "id": "t1", "status": "completed"},
        "if_match": 'W/"2"',
    }
    turn = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Update the task.",
        "tool_calls": [{"type": "function", "function": {"name": "fhir_request", "arguments": call}}],
    }
    prompt = [{"role": "user", "content": "Close the task."}]
    options = {"tools": tools, "tokenize": True, "return_dict": False}
    prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, **options)
    full = tokenizer.apply_chat_template(prompt + [turn], **options)
    if full[: len(prefix)] != prefix:
        raise RuntimeError("The generation prompt does not prefix the rendered turn")
    if '"title": "If None Exist"' not in tokenizer.decode(prefix):
        raise RuntimeError("The prompt does not carry the evaluation's tool schema")
    parsed = parse_response(tokenizer, full[len(prefix) :], prefix=prefix, tools=tools)
    got = (parsed.get("tool_calls") or [{}])[0].get("function", {})
    if got.get("name") != "fhir_request" or got.get("arguments") != call:
        raise RuntimeError("Tool call did not parse back: " + json.dumps(parsed))
    print(json.dumps({"check": "ok", "prompt_tokens": len(prefix)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--check", action="store_true", help="Only run the CPU template check")
    p.add_argument("--tasks", type=Path, help="build_grpo_tasks.py output")
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--generations", type=int, default=8, help="Rollouts per task")
    p.add_argument("--tasks-per-step", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--max-model-length", type=int, default=24576)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--vllm-memory", type=float, default=0.3)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.check:
        check(args.model)
        return
    if not (args.tasks and args.output):
        p.error("--tasks and --output are required for training")

    transformers = pin_tool_schema()
    import torch
    from trl import GRPOConfig, GRPOTrainer

    completions = args.tasks_per_step * args.generations
    if completions % args.micro_batch:
        raise ValueError("tasks-per-step x generations must divide into micro-batches")
    config = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=min(5, args.steps),
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions // args.micro_batch,
        num_generations=args.generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=args.max_turns,
        temperature=args.temperature,
        top_p=1.0,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_memory,
        vllm_max_model_length=args.max_model_length,
        beta=0.0,
        mask_truncated_completions=True,
        reward_weights=[1.0] + [0.0] * len(LOGGED),
        bf16=True,
        gradient_checkpointing=True,
        model_init_kwargs={"dtype": "float32"},
        trust_remote_code=True,
        logging_steps=1,
        save_steps=args.save_every,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
    )
    tokenizer = tokenizer_for(transformers, args.model)

    class Log(transformers.TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **kwargs):
            with (args.output / "train-log.jsonl").open("a") as out:
                out.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

        def on_save(self, _args, state, control, **kwargs):
            # Checkpoints keep FP32 weights; serve them with the starting model's files.
            servable(args.model, args.output / f"checkpoint-{state.global_step}")

    trainer = GRPOTrainer(
        model=args.model,
        processing_class=tokenizer,
        reward_funcs=[graded_reward, *(logged(name) for name in LOGGED)],
        train_dataset=task_dataset(args.tasks),
        args=config,
        environment_factory=FhirEpisode,
        callbacks=[Log()],
    )
    trainer.train()
    target = args.output / "model"
    model = trainer.accelerator.unwrap_model(trainer.model)
    model.to(torch.bfloat16).save_pretrained(target, safe_serialization=True)
    servable(args.model, target)


if __name__ == "__main__":
    main()
