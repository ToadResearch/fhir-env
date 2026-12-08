#!/usr/bin/env python3
"""Grade judge items with an OpenAI-compatible model and score agreement.

Each item (scripts/build_judge_set.py) carries a task prompt, the reference
answer and a candidate reply; its label is the strict scorer's verdict. The
judge sees the same reference and decides correct/incorrect. Agreement is
reported overall and per set, edit type and source model, with the false-accept
rate (wrong answers passed), which matters most if a judge ever feeds a reward.
Standard library only, so it runs on cluster nodes without a virtualenv.
"""

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = (
    "You grade answers for a clinical records benchmark. You compare a "
    "candidate's final answer with the reference answer under the task's answer "
    "contract, strictly and without partial credit."
)
RULES = (
    "Grade only the candidate's `answer` object; ignore its `evidence` citations "
    "and any prose or code fences around the JSON. The answer is correct only if "
    "it has exactly the same keys as the reference and every value matches: the "
    "same strings, numbers (5 and 5.0 are equal), booleans, dates, and lists with "
    "the same items in the same order. Key order does not matter."
)
INSTRUCTIONS = (
    RULES
    + ' Reply with only one JSON object: {"verdict": "correct"} or {"verdict": "incorrect"}.'
)
VERDICT = re.compile(r'"verdict"\s*:\s*"(correct|incorrect)"', re.IGNORECASE)
RUBRIC_SYSTEM = (
    "You grade a clinician-facing answer about a synthetic patient chart against a "
    "rubric. Judge every criterion independently, from the answer text alone."
)
RUBRIC_RULES = (
    "A fact criterion is met only if the answer states that item with the same values, "
    "units and dates (5 and 5.0 are equal; wording and order may differ); a wrong value "
    "or date does not meet it. Reply with only one JSON object mapping each criterion "
    'id to true or false, e.g. {"c1": true, "c2": false}.'
)


def packet(item):
    """The task, reference and candidate every judge sees."""
    return (
        f"## Task given to the agent\n{item['question']}\n\n"
        "## Reference answer (correct)\n```json\n"
        f"{json.dumps(item['reference'], indent=2)}\n```\n\n"
        f"## Candidate's final reply\n{item['candidate']}"
    )


def prompt(item):
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"{packet(item)}\n\n## Instructions\n{INSTRUCTIONS}",
        },
    ]


def rubric_prompt(item):
    criteria = "\n".join(f"- {c['id']}: {c['text']}" for c in item["rubric"])
    return [
        {"role": "system", "content": item.get("system", RUBRIC_SYSTEM)},
        {
            "role": "user",
            "content": (
                f"## Request\n{item['question']}\n\n"
                f"## Answer to grade\n{item['candidate']}\n\n"
                f"## Rubric\n{criteria}\n\n## Instructions\n{item.get('rules', RUBRIC_RULES)}"
            ),
        },
    ]


def parse_rubric(text, ids):
    """Per-criterion verdicts from the last JSON object naming them; None if absent."""
    for match in reversed(list(re.finditer(r"\{[^{}]*\}", text or ""))):
        try:
            data = json.loads(match.group())
        except ValueError:
            continue
        if isinstance(data, dict) and any(i in data for i in ids):
            return {i: data[i] if isinstance(data.get(i), bool) else None for i in ids}
    return dict.fromkeys(ids)


def parse(text):
    """True/False for correct/incorrect; None when no verdict can be read."""
    found = VERDICT.findall(text or "")
    if found:
        return found[-1].lower() == "correct"
    words = re.findall(r"\b(incorrect|correct)\b", (text or "").lower())
    return words[-1] == "correct" if words else None


def ask(base_url, model, messages, extra, timeout=600):
    body = {"model": model, "messages": messages, **extra}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.loads(response.read())
    message = reply["choices"][0]["message"]
    return {
        "content": message.get("content") or "",
        "seconds": time.perf_counter() - started,
        "completion_tokens": (reply.get("usage") or {}).get("completion_tokens"),
    }


def judge(items, base_url, model, extra, concurrency=32):
    def one(item):
        messages = rubric_prompt(item) if "rubric" in item else prompt(item)
        try:
            answer = ask(base_url, model, messages, extra)
        except Exception as error:  # noqa: BLE001 -- a failed call is a missing verdict
            answer = {"content": "", "error": f"{type(error).__name__}: {error}"}
        if "rubric" in item:
            ids = [c["id"] for c in item["rubric"]]
            return {
                "id": item["id"],
                "verdicts": parse_rubric(answer["content"], ids),
                **answer,
            }
        return {
            "id": item["id"],
            "label": item["label"],
            "verdict": parse(answer["content"]),
            **answer,
        }

    with ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(one, items))


def agreement(pairs):
    """Accuracy, Cohen's kappa and error rates; missing verdicts count as wrong."""
    n = len(pairs)
    if not n:
        return {}
    answered = [(label, verdict) for label, verdict in pairs if verdict is not None]
    accuracy = sum(label == verdict for label, verdict in pairs) / n
    positives = [verdict for label, verdict in pairs if label]
    negatives = [verdict for label, verdict in pairs if not label]
    result = {
        "n": n,
        "accuracy": round(accuracy, 4),
        "missing": round(1 - len(answered) / n, 4),
        "false_accept": round(sum(v is True for v in negatives) / len(negatives), 4)
        if negatives
        else None,
        "false_reject": round(sum(v is not True for v in positives) / len(positives), 4)
        if positives
        else None,
    }
    if answered:
        observed = sum(label == verdict for label, verdict in answered) / len(answered)
        p_label = sum(label for label, _ in answered) / len(answered)
        p_judge = sum(bool(verdict) for _, verdict in answered) / len(answered)
        expected = p_label * p_judge + (1 - p_label) * (1 - p_judge)
        result["kappa"] = (
            round((observed - expected) / (1 - expected), 4) if expected < 1 else None
        )
    return result


def summarize(items, results):
    by_id = {r["id"]: r for r in results}
    groups = defaultdict(list)
    for item in items:
        result = by_id[item["id"]]
        pair = (item["label"], result["verdict"])
        groups["all"].append(pair)
        groups[f"set:{item['set']}"].append(pair)
        key = item.get("transform") or item.get("model")
        groups[f"{item['set']}:{key}"].append(pair)
    seconds = [r["seconds"] for r in results if "seconds" in r]
    tokens = [r["completion_tokens"] for r in results if r.get("completion_tokens")]
    return {
        "groups": {name: agreement(pairs) for name, pairs in sorted(groups.items())},
        "errors": sum("error" in r for r in results),
        "mean_seconds": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "mean_completion_tokens": round(sum(tokens) / len(tokens), 1)
        if tokens
        else None,
    }


def summarize_rubric(items, results):
    """Criterion agreement by kind, edit and family, plus answer-level agreement:
    all criteria met, and the absolute error of the fraction met."""
    by_id = {r["id"]: r for r in results}
    groups, all_pass, errors = defaultdict(list), [], []
    for item in items:
        verdicts = by_id[item["id"]]["verdicts"]
        kinds = {c["id"]: c["kind"] for c in item["rubric"]}
        for cid, label in item["labels"].items():
            pair = (label, verdicts.get(cid))
            groups["all"].append(pair)
            groups[f"kind:{kinds[cid]}"].append(pair)
            groups[f"edit:{item['edit']}"].append(pair)
        labels = list(item["labels"].values())
        judged = [verdicts.get(cid) for cid in item["labels"]]
        all_pass.append((all(labels), all(v is True for v in judged)))
        errors.append(abs(sum(labels) - sum(v is True for v in judged)) / len(labels))
    seconds = [r["seconds"] for r in results if "seconds" in r]
    tokens = [r["completion_tokens"] for r in results if r.get("completion_tokens")]
    return {
        "groups": {name: agreement(pairs) for name, pairs in sorted(groups.items())},
        "all_pass": agreement(all_pass),
        "score_mae": round(sum(errors) / len(errors), 4) if errors else None,
        "errors": sum("error" in r for r in results),
        "mean_seconds": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "mean_completion_tokens": round(sum(tokens) / len(tokens), 1)
        if tokens
        else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", type=Path)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument(
        "--extra",
        default="{}",
        help="JSON of extra request fields, e.g. reasoning_effort or chat_template_kwargs",
    )
    args = p.parse_args()
    items = [json.loads(line) for line in args.items.read_text().splitlines() if line]
    extra = {
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        **json.loads(args.extra),
    }
    started = time.perf_counter()
    results = judge(items, args.base_url, args.model, extra, args.concurrency)
    rubric = "rubric" in items[0]
    summary = (summarize_rubric if rubric else summarize)(items, results)
    summary.update(
        model=args.model, wall_seconds=round(time.perf_counter() - started, 1)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "verdicts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results)
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    keys = ("all",) if rubric else ("all", "set:controlled", "set:natural")
    print(json.dumps({k: summary["groups"][k] for k in keys}))


if __name__ == "__main__":
    main()
