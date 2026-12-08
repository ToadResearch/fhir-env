#!/usr/bin/env python3
"""Build a labelled set for testing LLM judges against the strict answer scorer.

Each item pairs a task prompt and its gold answer (the reference) with a
candidate reply; the label is the scorer's own verdict, answer_equal on the
fence-tolerant parse. Two sets:

- natural: real final replies from saved evaluation traces, balanced between
  correct and incorrect answers and stratified by model;
- controlled: the gold answer rewritten in ways the scorer accepts (key order,
  fences, int/float) or subtly corrupted (one value, one date, one list item, a
  key, a boolean), so judges are tested on exact structured grading.
"""

import argparse
import copy
import datetime
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from fhir_query_rl.protocol import parse_object
from fhir_query_rl.scoring import answer_equal

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def episodes(paths):
    for path in paths:
        suite = path.parent.name
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            case = episode["task"]["data"]["case"]
            for trace in episode["traces"]:
                nodes = [n["message"] for n in trace["nodes"] if n.get("message")]
                question = next(
                    (m["content"] for m in nodes if m["role"] == "user"), None
                )
                final = nodes[-1] if nodes and nodes[-1]["role"] == "assistant" else {}
                yield {
                    "suite": suite,
                    "case": case,
                    "model": trace["agent"]["config"].get("model", "?"),
                    "question": question,
                    "candidate": final.get("content") or "",
                }


def verdict(reference, candidate):
    """The scorer's answer verdict, or None when the reply has no answer object."""
    try:
        parsed = parse_object(candidate, allow_fence=True)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict) or "answer" not in parsed:
        return None
    return answer_equal(reference, parsed["answer"])


def leaves(value, path=()):
    """Paths to every scalar inside a JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from leaves(item, (*path, index))
    else:
        yield path


def get(value, path):
    for step in path:
        value = value[step]
    return value


def put(value, path, new):
    get(value, path[:-1])[path[-1]] = new


def lists(value, path=()):
    if isinstance(value, list):
        yield path
    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from lists(item, (*path, key))


def shifted(text, days):
    day = datetime.date.fromisoformat(text) + datetime.timedelta(days=days)
    return day.isoformat()


def corruptions(answer, rng):
    """Single-edit wrong answers, keyed by edit type."""
    out = {}
    scalars = [p for p in leaves(answer) if p]
    strings = [p for p in scalars if isinstance(get(answer, p), str)]
    dates = [p for p in strings if DATE.match(get(answer, p))]
    numbers = [
        p
        for p in scalars
        if isinstance(get(answer, p), (int, float))
        and not isinstance(get(answer, p), bool)
    ]
    flags = [p for p in scalars if isinstance(get(answer, p), bool)]
    words = [p for p in strings if p not in dates and get(answer, p)]
    if dates:
        wrong = copy.deepcopy(answer)
        path = rng.choice(dates)
        put(wrong, path, shifted(get(answer, path), rng.choice([-1, 1])))
        out["date_off_by_one"] = wrong
    if numbers:
        wrong = copy.deepcopy(answer)
        path = rng.choice(numbers)
        value = get(answer, path)
        put(wrong, path, round(value * 1.1 + 1, 2) if value else 1)
        out["number_changed"] = wrong
    if words:
        wrong = copy.deepcopy(answer)
        path = rng.choice(words)
        value = get(answer, path)
        others = sorted({get(answer, p) for p in words} - {value})
        put(wrong, path, rng.choice(others) if others else value + " (unverified)")
        out["string_changed"] = wrong
    if flags:
        wrong = copy.deepcopy(answer)
        path = rng.choice(flags)
        put(wrong, path, not get(answer, path))
        out["boolean_flipped"] = wrong
    nonempty = [p for p in lists(answer) if len(get(answer, p)) >= 1]
    if nonempty:
        wrong = copy.deepcopy(answer)
        path = rng.choice(nonempty)
        items = get(wrong, path)
        items.pop(rng.randrange(len(items)))
        out["list_item_dropped"] = wrong
    distinct = [
        p for p in lists(answer) if len({json.dumps(x) for x in get(answer, p)}) > 1
    ]
    if distinct:
        wrong = copy.deepcopy(answer)
        items = get(wrong, rng.choice(distinct))
        items.reverse()
        out["list_order_changed"] = wrong
    if isinstance(answer, dict) and len(answer) > 1:
        wrong = copy.deepcopy(answer)
        wrong.pop(rng.choice(sorted(answer)))
        out["key_missing"] = wrong
    return {
        kind: wrong for kind, wrong in out.items() if not answer_equal(answer, wrong)
    }


def equivalents(answer, evidence):
    """Replies the scorer accepts that differ from the plain gold rendering."""
    out = {}
    if isinstance(answer, dict) and len(answer) > 1:
        reordered = dict(reversed(list(answer.items())))
        out["keys_reordered"] = json.dumps({"evidence": evidence, "answer": reordered})
    out["fenced"] = (
        "```json\n"
        + json.dumps({"answer": answer, "evidence": evidence}, indent=2)
        + "\n```"
    )
    floats = json.dumps({"answer": answer, "evidence": evidence})
    retyped = re.sub(r"(?<=: )(-?\d+)(?=[,}\]])", r"\1.0", floats)
    if retyped != floats:
        out["integers_as_floats"] = retyped
    return {
        kind: text
        for kind, text in out.items()
        if answer_equal(answer, parse_object(text, allow_fence=True)["answer"])
    }


def build(paths, natural_per_label, controlled_tasks, seed=17):
    rng = random.Random(seed)
    natural = defaultdict(list)
    tasks = {}
    for row in episodes(paths):
        reference = row["case"]["gold"]["answer"]
        label = verdict(reference, row["candidate"])
        tasks.setdefault(row["case"]["id"], row)
        if label is not None and row["question"]:
            natural[(row["model"], label)].append(row | {"label": label})
    items = []
    models = sorted({model for model, _ in natural})
    quota = max(1, natural_per_label // max(1, len(models)))
    for model in models:
        for label in (True, False):
            pool = sorted(
                natural[(model, label)], key=lambda r: (r["case"]["id"], r["candidate"])
            )
            for row in rng.sample(pool, min(quota, len(pool))):
                items.append(
                    item("natural", row, row["candidate"], row["label"], model=model)
                )
    chosen = rng.sample(sorted(tasks), min(controlled_tasks, len(tasks)))
    for task_id in chosen:
        row = tasks[task_id]
        gold = row["case"]["gold"]
        for kind, text in equivalents(gold["answer"], gold["evidence"]).items():
            items.append(item("controlled", row, text, True, transform=kind))
        wrong = corruptions(gold["answer"], rng)
        for kind in rng.sample(sorted(wrong), min(2, len(wrong))):
            text = json.dumps({"answer": wrong[kind], "evidence": gold["evidence"]})
            items.append(item("controlled", row, text, False, transform=kind))
    return items


def item(kind, row, candidate, label, **extra):
    case = row["case"]
    body = {
        "set": kind,
        "suite": row["suite"],
        "family": case["family"],
        "task_id": case["id"],
        "question": row["question"],
        "reference": case["gold"]["answer"],
        "candidate": candidate,
        "label": bool(label),
        **extra,
    }
    key = json.dumps([kind, case["id"], candidate, extra], sort_keys=True)
    return {"id": hashlib.sha256(key.encode()).hexdigest()[:16], **body}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--natural-per-label", type=int, default=400)
    p.add_argument("--controlled-tasks", type=int, default=150)
    args = p.parse_args()
    items = build(args.traces, args.natural_per_label, args.controlled_tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(i) + "\n" for i in items))
    counts = defaultdict(int)
    for i in items:
        counts[(i["set"], i["label"])] += 1
    print(
        json.dumps(
            {
                f"{s}/{'correct' if l else 'wrong'}": n
                for (s, l), n in sorted(counts.items())
            }
        )
    )


if __name__ == "__main__":
    main()
