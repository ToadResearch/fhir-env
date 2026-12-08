#!/usr/bin/env python3
"""Track spend on the temporary Claude API key and estimate what is left.

A standard API key cannot read its organization's balance or cost reports (the
Admin API needs an Admin key), so this keeps a ledger instead. It starts from a
balance read in the Console, adds every finished job recorded in
data/api-spend.jsonl, and prices the Claude baseline traces in
outputs/claude-baselines from their token counts at list price.

    python3 scripts/api_spend.py
    python3 scripts/api_spend.py --add "review notes" 10.92
    python3 scripts/api_spend.py --balance 65.31   # a new Console reading re-anchors it
"""

import argparse
import json
import time
from pathlib import Path

LEDGER = Path("data/api-spend.jsonl")
BASELINES = Path("outputs/claude-baselines")
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def baseline_spend():
    """Cost per baseline run directory, from the traces' token counts."""
    out = {}
    for run in sorted(BASELINES.glob("*")):
        model = next((m for m in PRICE if run.name.startswith(m)), "claude-haiku-5-5" if run.name == "smoke" else "claude-opus-5-5")
        tokens_in = tokens_out = 0
        for traces in run.glob("evals/*/traces.jsonl"):
            for line in traces.open():
                for trace in json.loads(line)["traces"]:
                    metrics = trace.get("metrics") or {}
                    tokens_in += metrics.get("model_input_tokens") or 0
                    tokens_out += metrics.get("model_output_tokens") or 0
        price_in, price_out = PRICE[model]
        out[run.name] = (tokens_in * price_in + tokens_out * price_out) / 1e6
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--add", nargs=2, metavar=("JOB", "DOLLARS"), help="Record a finished job")
    p.add_argument("--balance", type=float, help="Record a balance read in the Console")
    args = p.parse_args()
    if args.balance is not None:
        with LEDGER.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "balance": args.balance,
                                "baselines_at": round(sum(baseline_spend().values()), 4)}) + "\n")
    if args.add:
        with LEDGER.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "job": args.add[0], "dollars": float(args.add[1])}) + "\n")
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    # The latest balance reading anchors the estimate: count only jobs logged
    # after it, and baseline spend beyond the baseline total at that moment.
    last = max(i for i, r in enumerate(rows) if r.get("balance") is not None)
    start = rows[last]
    jobs = sum(r.get("dollars", 0) for r in rows[last + 1 :])
    baselines = baseline_spend()
    since = sum(baselines.values()) - start.get("baselines_at", 0.0)
    print(f"Balance read {start['time']}: ${start['balance']:.2f}")
    print(f"Jobs since then: ${jobs:.2f}; Claude baselines since then (list price): ${since:.2f}")
    for name, dollars in baselines.items():
        print(f"  {name} (total): ${dollars:.2f}")
    print(f"Estimated remaining: ${start['balance'] - jobs - since:.2f}")


if __name__ == "__main__":
    main()
