"""Build a clinician-style clinical suite as a sidecar corpus.

``--suite clinical`` (the default) compiles the five 0.5.0-clinical families;
``--suite hard`` compiles the six 0.6.0-clinical-hard families. Both replay
every reference plan through FhirStore and the strict scorer, and only then
publish {split}/tasks.jsonl, a relative {split}/shards symlink into the source
corpus and manifest.json. The source corpus is never modified; any replay
failure aborts the build without writing output. Two builds produce identical
files.

    uv run python scripts/build_clinical_suite.py \\
        --source data/synthetic-hospital-v0.4.0 --output data/clinical-v0.5.0
    uv run python scripts/build_clinical_suite.py --suite hard \\
        --source data/synthetic-hospital-v0.4.0 --output data/clinical-hard-v0.6.0
"""

import argparse
import json
import os
import sys
from pathlib import Path

from fhir_query_rl.clinical import CLINICAL, SPLITS, SuiteBuildError, build_suite
from fhir_query_rl.clinical_hard import HARD

# Suite name -> (suite, default output directory).
SUITES = {
    "clinical": (CLINICAL, Path("data/clinical-v0.5.0")),
    "hard": (HARD, Path("data/clinical-hard-v0.6.0")),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", choices=sorted(SUITES), default="clinical")
    parser.add_argument(
        "--source", type=Path, default=Path("data/synthetic-hospital-v0.4.0")
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new directory (default: data/clinical-v0.5.0 for clinical, "
        "data/clinical-hard-v0.6.0 for hard)",
    )
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="processes for reference replay (1..16)",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be in 1..16")
    suite, default_output = SUITES[args.suite]
    output = args.output or default_output
    try:
        manifest = build_suite(args.source, output, args.splits, args.workers, suite)
    except SuiteBuildError as error:
        print(f"clinical suite build failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "output": str(output),
                "version": manifest["version"],
                "task_counts": manifest["task_counts"],
                "replay": {
                    split: {
                        "tasks": replay["tasks"],
                        "strict_success": replay["strict_success"],
                        "plan_derived_answer": replay["plan_derived_answer"],
                    }
                    for split, replay in manifest["replay"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
