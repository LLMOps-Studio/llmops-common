"""
Judge-model validation workflow: sample real judge-scored outputs for a
human to label, then compute Cohen's kappa between the judge and the
human labels.

Usage:
    # 1. Export a batch of judge-scored outputs to JSON -- a list of
    #    objects, each shaped like:
    #    {"query": "...", "context": "...", "actual": "...",
    #     "judge_faithfulness": 0.9, "judge_relevance": 0.8}
    #    (e.g. from a real rag-benchmark-lab batch run's judge scores).
    #
    # 2. Sample N of them into a labeling CSV:
    python scripts/validate_judge_labeling.py sample \\
        --input judge_outputs.json --output labeling.csv --n 50
    #
    # 3. Open labeling.csv and fill in the human_faithfulness/
    #    human_relevance columns by hand (0 or 1 -- or any other integer
    #    scale, as long as it matches --thresholds below).
    #
    # 4. Compute the kappa report:
    python scripts/validate_judge_labeling.py report --input labeling.csv
"""

import argparse
import json
import sys
from pathlib import Path

from llmops_common.eval.validate_judge import (
    build_validation_report,
    read_labeled_csv,
    sample_for_labeling,
    write_labeling_csv,
)


def _run_sample(args: argparse.Namespace) -> None:
    judge_outputs = json.loads(Path(args.input).read_text(encoding="utf-8"))
    sampled = sample_for_labeling(judge_outputs, n=args.n, seed=args.seed)
    write_labeling_csv(sampled, Path(args.output))
    print(
        f"Sampled {len(sampled)} of {len(judge_outputs)} judge outputs -> "
        f"{args.output}. Fill in human_faithfulness/human_relevance, then "
        f"run the 'report' command."
    )


def _run_report(args: argparse.Namespace) -> None:
    labeled_records = read_labeled_csv(Path(args.input))
    report = build_validation_report(labeled_records, thresholds=tuple(args.thresholds))

    for dimension in ("faithfulness", "relevance"):
        result = getattr(report, dimension)
        if result is None:
            print(f"{dimension}: no labeled rows -- skipped.")
            continue
        print(
            f"{dimension}: kappa={result.kappa:.3f} "
            f"({result.interpretation}, n={result.n})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser(
        "sample", help="Sample judge outputs into a labeling CSV."
    )
    sample_parser.add_argument("--input", required=True, help="Judge outputs JSON.")
    sample_parser.add_argument("--output", required=True, help="Labeling CSV to write.")
    sample_parser.add_argument("--n", type=int, default=50, help="Sample size.")
    sample_parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    sample_parser.set_defaults(func=_run_sample)

    report_parser = subparsers.add_parser(
        "report", help="Compute Cohen's kappa from a labeled CSV."
    )
    report_parser.add_argument("--input", required=True, help="Labeled CSV to read.")
    report_parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5],
        help="Ascending thresholds to bin continuous judge scores (default: 0.5).",
    )
    report_parser.set_defaults(func=_run_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
