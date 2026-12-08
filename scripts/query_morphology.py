#!/usr/bin/env python3
"""How models build FHIR queries: morphology, vocabulary and time to first gold evidence.

Reads evaluation traces (evals/<cohort>/traces.jsonl) from several models or
checkpoints. Adapter evaluations of one RL run answer identical tasks, so the
same question can be compared across training stages. Reports:
- per model and cohort: tool calls, searches, reads and writes per episode;
  characters and parameters per search; chained parameters, _include,
  modifiers, date prefixes, sorting and patient scoping; resource types; and
  the calls (and rounds) needed to reach the first and all gold evidence;
- the search-parameter vocabulary ("keywords") and how its shares move;
- for a few tasks answered by every model, the first rollout's query sequence;
- optionally, training curves of the environment's query metrics from a
  prime-rl metrics.jsonl.
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import label

PREFIX = re.compile(r"^(ge|le|gt|lt|eq|ne|sa|eb|ap)\d")
SCOPE = {"patient", "subject", "beneficiary", "for"}
TIMING = (
    "first_evidence_call_observed",
    "all_evidence_call_observed",
    "first_evidence_round_observed",
)


def calls(trace):
    """(method, path, body) of every fhir_request the agent issued, in order."""
    out = []
    for node in trace.get("nodes", []):
        for call in node.get("message", {}).get("tool_calls") or []:
            function = call.get("function", call)
            if function.get("name") != "fhir_request":
                continue
            arguments = function.get("arguments")
            try:
                args = (
                    json.loads(arguments) if isinstance(arguments, str) else arguments
                )
            except ValueError:
                args = {}
            if isinstance(args, dict):
                out.append(
                    (
                        str(args.get("method", "GET")).upper(),
                        str(args.get("path", "")),
                        args.get("body"),
                    )
                )
    return out


def shape(method, path):
    """One call's kind, resource type and search features."""
    parts = urlsplit(path.lstrip("/"))
    segments = [s for s in parts.path.split("/") if s]
    kind = (
        "transaction"
        if method == "POST" and not segments
        else "search"
        if method == "GET" and len(segments) == 1 and segments[0] != "metadata"
        else "read"
        if method == "GET" and len(segments) >= 2
        else "metadata"
        if segments[:1] == ["metadata"]
        else {"POST": "create", "PUT": "update", "DELETE": "delete"}.get(
            method, "other"
        )
    )
    params = parse_qsl(parts.query, keep_blank_values=True)
    names = [key for key, _ in params]
    return {
        "kind": kind,
        "type": segments[0] if segments else "(root)",
        "chars": len(path),
        "params": len(params),
        "keywords": [re.split(r"[.:]", key)[0] for key in names],
        "chained": any("." in key for key in names),
        "include": any(key in ("_include", "_revinclude") for key in names),
        "modifier": any(":" in key and not key.startswith("_") for key in names),
        "date_prefix": any(PREFIX.match(value) for _, value in params),
        "sort": any(key in ("_sort", "_count") for key in names),
        "scoped": any(re.split(r"[.:]", key)[0] in SCOPE for key in names)
        or "_id" in names,
    }


def episodes(path):
    for line in Path(path).read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 2) if values else None


def summarize(rows):
    searches = [s for row in rows for s in row["shapes"] if s["kind"] == "search"]
    share = lambda key: (
        round(sum(s[key] for s in searches) / len(searches), 3) if searches else None
    )
    timing = {
        k: mean(
            row["metrics"].get(k) if (row["metrics"].get(k) or -1) >= 0 else None
            for row in rows
        )
        for k in TIMING
    }
    applicable = [r for r in rows if r["metrics"].get("first_evidence_applicable")]
    return {
        "episodes": len(rows),
        "success": mean(r["metrics"].get("workflow_success") for r in rows),
        "calls": mean(len(r["shapes"]) for r in rows),
        "searches": mean(sum(s["kind"] == "search" for s in r["shapes"]) for r in rows),
        "reads": mean(sum(s["kind"] == "read" for s in r["shapes"]) for r in rows),
        "writes": mean(
            sum(
                s["kind"] in ("create", "update", "delete", "transaction")
                for s in r["shapes"]
            )
            for r in rows
        ),
        "types": mean(len({s["type"] for s in r["shapes"]}) for r in rows),
        "chars/search": mean(s["chars"] for s in searches),
        "params/search": mean(s["params"] for s in searches),
        "chained": share("chained"),
        "include": share("include"),
        "modifier": share("modifier"),
        "date_prefix": share("date_prefix"),
        "sort": share("sort"),
        "scoped": share("scoped"),
        "call→1st gold": timing["first_evidence_call_observed"],
        "call→all gold": timing["all_evidence_call_observed"],
        "1st gold missed": round(
            sum(r["metrics"].get("first_evidence_censored", 0) for r in applicable)
            / len(applicable),
            3,
        )
        if applicable
        else None,
    }


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += [
        "| " + " | ".join("" if v is None else str(v) for v in row) + " |"
        for row in rows
    ]
    return "\n".join(out)


def curves(path, step=10):
    keys = [
        "agent_tool_calls",
        "query_characters_mean",
        "query_parameter_count_mean",
        "query_chain_depth_mean",
        "query_includes_mean",
        "distinct_filter_terms",
        "first_evidence_call_observed",
    ]
    buckets = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("step") is None:
            continue
        for key in keys:
            value = row.get(f"train/agg/all/agent/metrics/{key}/mean")
            if isinstance(value, (int, float)):
                buckets[int(row["step"]) // step * step][key].append(value)
    return table(
        ["steps", *keys],
        [
            [f"{s}–{s + step - 1}", *(mean(b[k]) for k in keys)]
            for s, b in sorted(buckets.items())
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "traces", nargs="+", type=Path, help="evals/<cohort>/traces.jsonl files"
    )
    p.add_argument("--examples", type=int, default=3, help="Tasks to show side by side")
    p.add_argument("--keywords", type=int, default=15)
    p.add_argument(
        "--metrics", type=Path, help="prime-rl metrics.jsonl for training curves"
    )
    args = p.parse_args()
    rows = defaultdict(list)
    for path in args.traces:
        cohort = path.parent.name
        for episode in episodes(path):
            case = episode["task"]["data"]["case"]
            for trace in episode["traces"]:
                model = label(trace["agent"]["config"].get("model", "?"))
                rows[(model, cohort)].append(
                    {
                        "task": case["id"],
                        "family": case["family"],
                        "metrics": trace.get("metrics") or {},
                        "calls": calls(trace),
                        "shapes": [shape(m, q) for m, q, _ in calls(trace)],
                    }
                )
    summaries = {key: summarize(value) for key, value in rows.items()}
    columns = list(next(iter(summaries.values())))
    print("## Query morphology by model and cohort\n")
    print(
        table(
            ["cohort", "model", *columns],
            [
                [c, m, *(s[k] for k in columns)]
                for (m, c), s in sorted(
                    summaries.items(), key=lambda kv: (kv[0][1], kv[0][0])
                )
            ],
        )
    )
    print("\n## Search-parameter vocabulary (share of searches using each parameter)\n")
    models = sorted({m for m, _ in rows})
    vocab = {}
    for model in models:
        searches = [
            s
            for (m, _), rs in rows.items()
            if m == model
            for r in rs
            for s in r["shapes"]
            if s["kind"] == "search"
        ]
        counts = Counter(k for s in searches for k in set(s["keywords"]))
        vocab[model] = (
            {k: round(v / len(searches), 3) for k, v in counts.items()}
            if searches
            else {}
        )
    top = [
        k
        for k, _ in Counter(
            {
                k: max(v.get(k, 0) for v in vocab.values())
                for v in vocab.values()
                for k in v
            }
        ).most_common(args.keywords)
    ]
    print(
        table(
            ["parameter", *models],
            [[k, *(vocab[m].get(k, 0) for m in models)] for k in top],
        )
    )
    print("\n## Same task, first rollout of each model\n")
    # Tasks every model answered, within each cohort.
    shared = set()
    for cohort in {c for _, c in rows}:
        sets = [{r["task"] for r in rs} for (m, c), rs in rows.items() if c == cohort]
        shared |= {(cohort, task) for task in set.intersection(*sets)}

    def spread(key):
        """How differently the models query this task: distinct first-rollout sequences."""
        cohort, task = key
        sequences = {
            tuple(f"{m} {q.split('?')[0]}" for m, q, _ in r["calls"])
            for model in models
            for r in rows.get((model, cohort), [])[:]
            if r["task"] == task
        }
        return (-len(sequences), task)

    for cohort, task in sorted(shared, key=spread)[: args.examples]:
        print(f"### {cohort} · {task}\n")
        for model in models:
            first = next(
                (r for r in rows.get((model, cohort), []) if r["task"] == task), None
            )
            if first is None:
                continue
            print(
                f"- **{model}** ({'success' if first['metrics'].get('workflow_success') else 'fail'}, "
                f"first gold at call {first['metrics'].get('first_evidence_call_observed')}):"
            )
            for method, path, body in first["calls"]:
                print(f"  - `{method} {path}`" + (" + body" if body else ""))
        print()
    if args.metrics:
        print("## Training curves (prime-rl train rollouts, mean per 10 steps)\n")
        print(curves(args.metrics))


if __name__ == "__main__":
    main()
