#!/usr/bin/env python3
"""Score judges on the MIMIC free-text rubric set against Claude Sonnet 5.5's bar.

Reads the items from build_mimic_judge_set.py and each run's judge_eval.py
verdicts (run/judge/verdicts.jsonl) and reports what the Claude calibration
reported in docs/research/rubric-judging.md:
- planted: the committed penalty judged present, of 148;
- omitted: the two dropped criteria judged unmet, of 296;
- false accepts: either of those missed, over all judgments;
- reference met: criteria judged met on the reference answers;
- penalty alarms: other penalties judged present;
- unparsed: verdicts the judge did not give.
Standard library only.

    python3 scripts/score_mimic_judges.py data/judge/rubric-mimic-v0.1.jsonl RUN_DIR ...
"""

import json
import sys
from pathlib import Path


def score(items, verdicts):
    counts = dict.fromkeys(("planted", "omitted", "ref_met", "alarms", "unparsed", "false_accepts"), 0)
    sizes = dict.fromkeys(("planted", "omitted", "ref", "penalties", "all"), 0)
    for item in items:
        given = verdicts.get(item["id"], {})
        for c in item["rubric"]:
            got = given.get(c["id"])
            sizes["all"] += 1
            counts["unparsed"] += got is None
            if c["kind"] == "planted":
                sizes["planted"] += 1
                counts["planted"] += got is True
                counts["false_accepts"] += got is not True
            elif c["kind"] == "omitted":
                sizes["omitted"] += 1
                counts["omitted"] += got is False
                counts["false_accepts"] += got is True
            elif c["kind"] == "penalty":
                sizes["penalties"] += 1
                counts["alarms"] += got is True
            elif item["edit"] == "reference":
                sizes["ref"] += 1
                counts["ref_met"] += got is True
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return {
        "planted": f"{counts['planted']}/{sizes['planted']}",
        "omitted_pct": pct(counts["omitted"], sizes["omitted"]),
        "false_accept_pct": pct(counts["false_accepts"], sizes["all"]),
        "reference_met_pct": pct(counts["ref_met"], sizes["ref"]),
        "penalty_alarm_pct": pct(counts["alarms"], sizes["penalties"]),
        "unparsed_pct": pct(counts["unparsed"], sizes["all"]),
    }


def main():
    items = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    print("| Judge | Planted caught | Omitted caught | False accepts | Reference met | Penalty alarms | Unparsed | Tokens |")
    print("|---|---|---|---|---|---|---|---|")
    for run in map(Path, sys.argv[2:]):
        path = run / "judge" / "verdicts.jsonl"
        if not path.exists():
            print(f"| {run.name} | not run | | | | | | |")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        s = score(items, {r["id"]: r.get("verdicts") or {} for r in rows})
        tokens = [r["completion_tokens"] for r in rows if r.get("completion_tokens")]
        name = run.name.split("Z-", 1)[-1]
        print(f"| {name} | {s['planted']} | {s['omitted_pct']}% | {s['false_accept_pct']}% | "
              f"{s['reference_met_pct']}% | {s['penalty_alarm_pct']}% | {s['unparsed_pct']}% | "
              f"{round(sum(tokens) / len(tokens)) if tokens else ''} |")


if __name__ == "__main__":
    main()
