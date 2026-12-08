"""Gate-0 renderer replay: bridge a recorded episode as prime-rl training would.

Run with the prime-rl interpreter (verifiers 0.4.x and renderers), CPU only:

    python scripts/replay_renderer.py TRACES.jsonl --episode 17 \
        --tokenizer MODEL_OR_TOKENIZER_DIR --renderer gpt-oss \
        --set reasoning_effort=medium --set auto_drop_analysis=false

Each recorded assistant turn is replayed as the tokens the model would have sampled.
Like verifiers' TrainClient, the script renders the first prompt, parses every
completion and bridges each tool-result tail onto prompt + completion. "samples=1"
means every turn merged into one training sample; every tool call must parse back
to its recorded name and arguments. The exit status is 1 otherwise.
"""

import argparse
import json
import sys

from pydantic import TypeAdapter
from renderers import RendererConfig, create_renderer
from renderers.base import load_tokenizer
from verifiers.v1.clients.train import tool_to_wire
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.types import Messages, Tool


def load_episode(path, index, task):
    with open(path, encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            episode = json.loads(line)
            if (task is None and i == index) or task == episode["task"]["key"]:
                return episode
    raise SystemExit("episode not found")


def harmony(tokenizer, message, recipient_in_role):
    """gpt-oss tokens after the <|start|>assistant<|channel|>analysis<|message|> prefill.

    Harmony allows the recipient in the role or the channel part of the header.
    """

    def text(value):
        return tokenizer.encode(value, add_special_tokens=False)

    def special(name):
        return [tokenizer.convert_tokens_to_ids(name)]

    ids = text(message.get("reasoning_content") or "") + special("<|end|>")
    for call in message.get("tool_calls") or []:
        name = "functions." + call["function"]["name"]
        ids += special("<|start|>")
        if recipient_in_role:
            ids += text("assistant to=" + name) + special("<|channel|>")
            ids += text("commentary json")
        else:
            ids += text("assistant") + special("<|channel|>")
            ids += text(f"commentary to={name} ") + special("<|constrain|>")
            ids += text("json")
        ids += special("<|message|>") + text(call["function"]["arguments"])
        ids += special("<|call|>")
    if message.get("tool_calls"):
        return ids
    ids += special("<|start|>") + text("assistant") + special("<|channel|>")
    ids += text("final") + special("<|message|>") + text(message.get("content") or "")
    return ids + special("<|return|>")


def rendered(renderer, wire, i, tools):
    """The renderer's own tokens for assistant message i (full-render difference)."""
    prompt = renderer.render(wire[:i], tools=tools, add_generation_prompt=True)
    full = renderer.render(wire[: i + 1], tools=tools).token_ids
    if full[: len(prompt.token_ids)] != prompt.token_ids:
        raise ValueError(f"rendered message {i} does not extend its generation prompt")
    return full[len(prompt.token_ids) :]


def check_parse(parsed, message):
    problems = []
    if (parsed.reasoning_content or "") != (
        message.get("reasoning_content") or ""
    ).strip():
        problems.append("reasoning differs")
    calls = message.get("tool_calls") or []
    if not calls and parsed.content != (message.get("content") or "").strip():
        problems.append("final content differs")
    if len(parsed.tool_calls) != len(calls):
        problems.append(
            f"{len(parsed.tool_calls)} tool calls parsed, {len(calls)} recorded"
        )
    for got, want in zip(parsed.tool_calls, calls):
        raw = want["function"]["arguments"]
        try:
            expected = ("ok", json.loads(raw))
        except json.JSONDecodeError:  # the model's own malformed JSON must stay visible
            expected = ("invalid_json", raw)
        if (got.status, got.name, got.arguments) != (
            expected[0],
            want["function"]["name"],
            expected[1],
        ):
            problems.append(f"call {got.name!r} status={got.status} arguments differ")
    return problems


def replay(renderer, wire, tools, completion_for):
    turns = [i for i, m in enumerate(wire) if m["role"] == "assistant"]
    prompt = renderer.render(
        wire[: turns[0]], tools=tools, add_generation_prompt=True
    ).token_ids
    samples, sampled, problems = 1, 0, []
    for k, i in enumerate(turns):
        completion = completion_for(i)
        sampled += len(completion)
        parsed = renderer.parse_response(completion, tools=tools, prompt_ids=prompt)
        problems += [f"turn {k}: {p}" for p in check_parse(parsed, wire[i])]
        if k + 1 == len(turns):
            return samples, prompt + completion, sampled, problems
        tail = wire[i + 1 : turns[k + 1]]
        bridged = renderer.bridge_to_next_turn(prompt, completion, tail, tools=tools)
        nxt = (
            bridged.token_ids
            if bridged is not None
            else renderer.render(
                wire[: turns[k + 1]], tools=tools, add_generation_prompt=True
            ).token_ids
        )
        if nxt[: len(prompt) + len(completion)] != prompt + completion:
            samples += 1  # the next prompt does not extend this turn: a new sample
        if bridged is None:
            problems.append(f"turn {k}: bridge refused; full re-render used")
        prompt = nxt


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("traces")
    parser.add_argument("--episode", type=int, default=0, help="line index in traces")
    parser.add_argument("--task", help="task key instead of --episode")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--renderer", default="gpt-oss")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    args = parser.parse_args()

    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    config = TypeAdapter(RendererConfig).validate_python(
        {"name": args.renderer, **overrides}
    )
    tokenizer = load_tokenizer(args.tokenizer)
    renderer = create_renderer(tokenizer, config)

    episode = load_episode(args.traces, args.episode, args.task)
    (trace,) = episode["traces"]
    messages = TypeAdapter(Messages).validate_python(
        [n["message"] for n in trace["nodes"]]
    )
    wire = [message_to_wire(m) for m in messages]
    tools = [tool_to_wire(Tool.model_validate(t)) for t in trace["tools"]] or None

    forms = {"rendered": lambda i: rendered(renderer, wire, i, tools)}
    if args.renderer == "gpt-oss":
        forms["harmony-role"] = lambda i: harmony(tokenizer, wire[i], True)
        forms["harmony-channel"] = lambda i: harmony(tokenizer, wire[i], False)

    calls = sum(len(m.get("tool_calls") or []) for m in wire)
    print(
        f"task={episode['task']['key']} renderer={config.model_dump(exclude_defaults=True)} "
        f"turns={sum(m['role'] == 'assistant' for m in wire)} tool_calls={calls}"
    )
    failed = False
    full = renderer.render(wire, tools=tools).token_ids
    for form, completion_for in forms.items():
        try:
            samples, tokens, sampled, problems = replay(
                renderer, wire, tools, completion_for
            )
        except ValueError as error:  # e.g. a recorded turn without reasoning
            print(f"  {form}: unavailable ({error})")
            continue
        drift = next((j for j, (a, b) in enumerate(zip(full, tokens)) if a != b), None)
        if drift is None and len(full) != len(tokens):
            drift = min(len(full), len(tokens))
        print(
            f"  {form}: samples={samples} tokens={len(tokens)} sampled={sampled} "
            f"parse_problems={len(problems)} "
            + (
                "rerender=identical"
                if drift is None
                else f"rerender_diverges_at={drift}"
            )
        )
        if drift is not None:
            window = slice(max(0, drift - 8), drift + 16)
            print(f"    bridged:   {tokenizer.decode(tokens[window])!r}")
            print(f"    rerender:  {tokenizer.decode(full[window])!r}")
        for problem in problems:
            print("    " + problem)
        failed |= samples != 1 or bool(problems)
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
