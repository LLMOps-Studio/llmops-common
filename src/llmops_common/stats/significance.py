from collections.abc import Sequence

from pydantic import BaseModel
from scipy.stats import binomtest, chi2


class McNemarResult(BaseModel):
    """Result of a paired McNemar's test comparing two models on the same test set."""

    statistic: float
    p_value: float
    method: str  # "exact" or "chi2"
    b: int  # count where model_a correct, model_b incorrect
    c: int  # count where model_a incorrect, model_b correct
    # (b - c) / (b + c) -- net share of discordant pairs favoring model_a
    effect_size: float


def mcnemar_test(
    model_a_correct: Sequence[bool],
    model_b_correct: Sequence[bool],
    exact_threshold: int = 25,
) -> McNemarResult:
    """
    Paired McNemar's test: are two models significantly different on the
    same test set? Use this, not an independent-samples test, whenever both
    models are scored on identical inputs -- e.g. comparing two fine-tune
    versions on one golden dataset.

    Only the discordant pairs matter: b (model_a right, model_b wrong) and
    c (model_a wrong, model_b right). Items where both agree carry no
    information about which model is better.

    Falls back to the exact binomial test when there are fewer than
    `exact_threshold` discordant pairs (default 25, standard guidance for
    when McNemar's chi-square approximation becomes unreliable), otherwise
    uses the continuity-corrected chi-square statistic.

    Raises:
        ValueError: if the two sequences have different lengths.
    """
    if len(model_a_correct) != len(model_b_correct):
        raise ValueError("model_a_correct and model_b_correct must be the same length")

    b = sum(1 for a, bb in zip(model_a_correct, model_b_correct) if a and not bb)
    c = sum(1 for a, bb in zip(model_a_correct, model_b_correct) if not a and bb)
    n_discordant = b + c

    if n_discordant == 0:
        return McNemarResult(
            statistic=0.0, p_value=1.0, method="exact", b=b, c=c, effect_size=0.0
        )

    effect_size = (b - c) / n_discordant

    if n_discordant < exact_threshold:
        result = binomtest(min(b, c), n_discordant, p=0.5, alternative="two-sided")
        return McNemarResult(
            statistic=float(min(b, c)),
            p_value=result.pvalue,
            method="exact",
            b=b,
            c=c,
            effect_size=effect_size,
        )

    statistic = (abs(b - c) - 1) ** 2 / n_discordant
    p_value = float(1 - chi2.cdf(statistic, df=1))
    return McNemarResult(
        statistic=statistic,
        p_value=p_value,
        method="chi2",
        b=b,
        c=c,
        effect_size=effect_size,
    )


class HolmCorrectionResult(BaseModel):
    """Holm-Bonferroni step-down correction result, aligned to input order."""

    rejected: list[bool]
    adjusted_p_values: list[float]


def holm_correction(
    p_values: Sequence[float], alpha: float = 0.05
) -> HolmCorrectionResult:
    """
    Holm-Bonferroni correction for multiple comparisons run at once (e.g.
    several model/prompt variants each compared against a baseline). Less
    conservative than a flat Bonferroni correction while still controlling
    the family-wise error rate.

    Returns adjusted p-values and per-hypothesis rejection decisions, both
    in the same order as the input `p_values`.
    """
    m = len(p_values)
    if m == 0:
        return HolmCorrectionResult(rejected=[], adjusted_p_values=[])

    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted_sorted: list[float] = []
    running_max = 0.0
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * p_values[idx]
        running_max = max(running_max, adjusted)
        adjusted_sorted.append(min(running_max, 1.0))

    adjusted_p_values = [0.0] * m
    for rank, idx in enumerate(order):
        adjusted_p_values[idx] = adjusted_sorted[rank]

    rejected = [p <= alpha for p in adjusted_p_values]
    return HolmCorrectionResult(rejected=rejected, adjusted_p_values=adjusted_p_values)
