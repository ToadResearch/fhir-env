#!/usr/bin/env python3
"""Grade judge items with a decision model (Liquid d1) and score agreement.

A decision model answers a yes/no question about a state in one forward pass,
returning P(yes) instead of generated text. The state is the packet every judge
sees (task, reference, candidate) and the question carries judge_eval.py's rules.
Verdicts use P(yes) >= 0.5. Because the model card asks for thresholds
calibrated on the user's own data, the summary adds the ROC AUC and a threshold
fitted on a random half of the items and scored on the other half.
With --rubric the one question becomes a rubric: one criterion per reference
field plus "no other keys", all asked in the same pass. An item passes when
every criterion does; its score is the smallest P(yes).
Runs inside the vLLM image, with the campaign's transformers overlay first on
PYTHONPATH (d1 needs transformers >= 5.19 and trust_remote_code).
"""

import argparse
import itertools
import json
import random
import time
from pathlib import Path

from judge_eval import RULES, agreement, packet, summarize, summarize_rubric

QUESTION = "Is the candidate's answer correct? " + RULES
FIELD = (
    "In the candidate's final `answer` object, is `{key}` equal to {value}? "
    "Numbers compare by value (5 equals 5.0), strings exactly, and lists need the "
    "same items in the same order; ignore prose and code fences around the JSON."
)
NO_EXTRA = (
    "Does the candidate's final `answer` object have no keys other than {keys}? "
    "Ignore its `evidence` list."
)


def state(item):
    """What the model reads: the judge packet, or a written rubric's request and answer."""
    if "rubric" in item:
        return f"## Request\n{item['question']}\n\n## Answer\n{item['candidate']}"
    return packet(item)


def questions(item, derived, single):
    """A written rubric's criteria, criteria derived from the reference, or one question."""
    if "rubric" in item:
        return {
            c["id"]: {"type": "noul", "instructions": c["text"]} for c in item["rubric"]
        }
    return rubric(item) if derived else single


def rubric(item):
    """Named yes/no criteria from the reference answer, asked in one pass."""
    reference = item["reference"]
    criteria = {
        f"field_{i}": {
            "type": "noul",
            "instructions": FIELD.format(key=key, value=json.dumps(value)),
        }
        for i, (key, value) in enumerate(sorted(reference.items()))
    }
    keys = ", ".join(f"`{key}`" for key in sorted(reference))
    criteria["no_extra_keys"] = {
        "type": "noul",
        "instructions": NO_EXTRA.format(keys=keys),
    }
    return criteria


def auroc(pairs):
    """P(score of a correct item > score of an incorrect one), ties counted half."""
    positives = [p for label, p in pairs if label]
    negatives = [p for label, p in pairs if not label]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return round(wins / (len(positives) * len(negatives)), 4)


def calibrate(pairs, seed=0):
    """Fit the accuracy-maximizing threshold on one random half, score the other."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    fit, held = pairs[: len(pairs) // 2], pairs[len(pairs) // 2 :]
    scores = sorted({p for _, p in fit})
    # Midpoints between neighbouring scores, plus accept-all and reject-all.
    candidates = [
        scores[0],
        *((a + b) / 2 for a, b in itertools.pairwise(scores)),
        scores[-1] + 1e-9,
    ]
    threshold = max(
        candidates, key=lambda t: sum((p >= t) == label for label, p in fit)
    )
    return {
        "threshold": threshold,
        "held_out": agreement([(label, p >= threshold) for label, p in held]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", type=Path)
    p.add_argument("--model", required=True, help="Local snapshot directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rubric", action="store_true", help="One criterion per field")
    args = p.parse_args()
    import torch
    from transformers import AutoModel

    items = [json.loads(line) for line in args.items.read_text().splitlines() if line]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    started = time.perf_counter()
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, dtype=dtype, local_files_only=True
    ).to(device)
    loaded = time.perf_counter()
    question = {"correct": {"type": "noul", "instructions": QUESTION}}
    results = []
    for start in range(0, len(items), args.batch_size):
        batch = items[start : start + args.batch_size]
        tick = time.perf_counter()
        requests = [(state(i), questions(i, args.rubric, question)) for i in batch]
        outputs = list(model.system_one_batch(requests))
        seconds = (time.perf_counter() - tick) / len(batch)
        for item, out in zip(batch, outputs, strict=True):
            criteria = {k: float(v["noul"]) for k, v in out["answers"].items()}
            p_yes = min(criteria.values())
            results.append(
                {
                    "id": item["id"],
                    "seconds": seconds,
                    "p_yes": p_yes,
                    **(
                        {"verdicts": {k: p >= 0.5 for k, p in criteria.items()}}
                        if "rubric" in item
                        else {"label": item["label"], "verdict": p_yes >= 0.5}
                    ),
                    **(
                        {"criteria": criteria}
                        if args.rubric or "rubric" in item
                        else {}
                    ),
                }
            )
    if "rubric" in items[0]:
        # Written rubrics: score each criterion's P(yes) against its own label.
        summary = summarize_rubric(items, results)
        pairs = [
            (label, r["criteria"][cid])
            for item, r in zip(items, results, strict=True)
            for cid, label in item["labels"].items()
        ]
    else:
        summary = summarize(items, results)
        pairs = [(r["label"], r["p_yes"]) for r in results]
    summary.update(
        model=args.model,
        mode="rubric" if args.rubric else "single question",
        device=device,
        load_seconds=round(loaded - started, 1),
        wall_seconds=round(time.perf_counter() - started, 1),
        auroc=auroc(pairs),
        calibrated=calibrate(pairs),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "verdicts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in results)
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"all": summary["groups"]["all"], "auroc": summary["auroc"]}))


if __name__ == "__main__":
    main()
