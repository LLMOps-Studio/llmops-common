import csv
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def bin_continuous_score(score: float, thresholds: Sequence[float] = (0.5,)) -> int:
    """
    Bins a continuous [0,1] judge score into an ordinal integer label, so it
    can be compared against coarser human labels of the same granularity.

    `thresholds=(0.5,)` (the default) gives a binary 0/1 label;
    `thresholds=(0.33, 0.66)` gives a 0/1/2 label; and so on.
    """
    label = 0
    for threshold in thresholds:
        if score >= threshold:
            label += 1
    return label


def cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """
    Cohen's kappa: chance-corrected agreement between two raters' categorical
    labels (e.g. a judge model's binned score vs. a human's label).

    kappa = (p_o - p_e) / (1 - p_e), where p_o is the observed agreement
    rate and p_e is the agreement rate expected by chance given each
    rater's marginal label distribution.

    Raises:
        ValueError: if the two sequences differ in length, or are empty.
    """
    if len(rater_a) != len(rater_b):
        raise ValueError("rater_a and rater_b must be the same length")
    n = len(rater_a)
    if n == 0:
        raise ValueError("rater_a/rater_b must not be empty")

    observed_agreement = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n

    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = set(counts_a) | set(counts_b)
    expected_agreement = sum(
        (counts_a.get(c, 0) / n) * (counts_b.get(c, 0) / n) for c in categories
    )

    if expected_agreement == 1.0:
        # Both raters used exactly one (the same) category for every item --
        # agreement is only trivially "perfect", not informative. Treat as
        # perfect agreement rather than dividing by zero.
        return 1.0
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) benchmark scale for interpreting Cohen's kappa."""
    if kappa < 0:
        return "no agreement"
    if kappa < 0.20:
        return "slight agreement"
    if kappa < 0.40:
        return "fair agreement"
    if kappa < 0.60:
        return "moderate agreement"
    if kappa < 0.80:
        return "substantial agreement"
    return "almost perfect agreement"


def compute_judge_kappa(
    judge_scores: Sequence[float],
    human_labels: Sequence[int],
    thresholds: Sequence[float] = (0.5,),
) -> float:
    """
    Cohen's kappa between a judge's continuous [0,1] scores (binned via
    `thresholds` to match the human labels' granularity) and human labels.
    """
    if len(judge_scores) != len(human_labels):
        raise ValueError("judge_scores and human_labels must be the same length")
    binned_judge_labels = [bin_continuous_score(s, thresholds) for s in judge_scores]
    return cohens_kappa(binned_judge_labels, human_labels)


LABELING_CSV_FIELDS = [
    "index",
    "query",
    "context",
    "actual",
    "judge_faithfulness",
    "judge_relevance",
    "human_faithfulness",
    "human_relevance",
]


def sample_for_labeling(
    judge_outputs: Sequence[dict[str, Any]], n: int = 50, seed: int | None = None
) -> list[dict[str, Any]]:
    """
    Samples `n` real judge-scored outputs (each expected to have `query`,
    `context`, `actual`, `judge_faithfulness`, `judge_relevance` keys -- the
    shape rag-benchmark-lab's judge-evaluated batch runs produce) for a
    human to label. Sampling without replacement; returns all outputs if
    there are fewer than `n`.
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    rng = random.Random(seed)
    population = list(judge_outputs)
    sample_size = min(n, len(population))
    return rng.sample(population, sample_size)


def write_labeling_csv(records: Sequence[dict[str, Any]], output_path: Path) -> None:
    """
    Writes a labeling CSV: one row per sampled judge output, with
    `human_faithfulness`/`human_relevance` columns left blank for a human to
    fill in by hand (e.g. with 0/1) before running `build_validation_report`.
    """
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LABELING_CSV_FIELDS)
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow(
                {
                    "index": index,
                    "query": record.get("query", ""),
                    "context": record.get("context", ""),
                    "actual": record.get("actual", ""),
                    "judge_faithfulness": record.get("judge_faithfulness", ""),
                    "judge_relevance": record.get("judge_relevance", ""),
                    "human_faithfulness": "",
                    "human_relevance": "",
                }
            )


def read_labeled_csv(input_path: Path) -> list[dict[str, Any]]:
    """Reads back a labeling CSV (see `write_labeling_csv`) after a human
    has filled in its `human_faithfulness`/`human_relevance` columns."""
    with open(input_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class KappaResult(BaseModel):
    """Cohen's kappa for one judge dimension (e.g. faithfulness) vs. human labels."""

    kappa: float
    interpretation: str
    n: int


class ValidationReport(BaseModel):
    """Judge-vs-human agreement report across both judged dimensions."""

    faithfulness: KappaResult | None
    relevance: KappaResult | None


def build_validation_report(
    labeled_records: Sequence[dict[str, Any]], thresholds: Sequence[float] = (0.5,)
) -> ValidationReport:
    """
    Computes a Cohen's kappa validation report from a labeling CSV's rows
    (see `read_labeled_csv`). Rows with a blank human label for a dimension
    are excluded from that dimension's kappa -- a partially-labeled sample
    still produces a result for whichever dimension is complete.
    """

    def _kappa_for(dimension: str) -> KappaResult | None:
        judge_scores = []
        human_labels = []
        for record in labeled_records:
            human_value = record.get(f"human_{dimension}", "")
            if human_value in (None, ""):
                continue
            judge_scores.append(float(record[f"judge_{dimension}"]))
            human_labels.append(int(human_value))

        if not judge_scores:
            return None

        kappa = compute_judge_kappa(judge_scores, human_labels, thresholds)
        return KappaResult(
            kappa=kappa, interpretation=interpret_kappa(kappa), n=len(judge_scores)
        )

    return ValidationReport(
        faithfulness=_kappa_for("faithfulness"),
        relevance=_kappa_for("relevance"),
    )
