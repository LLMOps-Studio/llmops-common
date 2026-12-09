"""Result models of the shared statistics."""

from pydantic import BaseModel


class WilsonInterval(BaseModel):
    """A Wilson score confidence interval for a binomial proportion."""

    proportion: float
    lower: float
    upper: float
    confidence: float
    n: int


class McNemarResult(BaseModel):
    """Result of a paired McNemar's test comparing two models on the same test set."""

    statistic: float
    p_value: float
    method: str  # "exact" or "chi2"
    b: int  # count where model_a correct, model_b incorrect
    c: int  # count where model_a incorrect, model_b correct
    # (b - c) / (b + c) -- net share of discordant pairs favoring model_a
    effect_size: float


class HolmCorrectionResult(BaseModel):
    """Holm-Bonferroni step-down correction result, aligned to input order."""

    rejected: list[bool]
    adjusted_p_values: list[float]


class PairedDifferenceInterval(BaseModel):
    """Confidence interval of p_candidate - p_baseline on the same items."""

    difference: float
    lower: float
    upper: float
    confidence: float
    n: int
    # The 2x2 table: both passed, only the baseline, only the candidate, neither.
    both: int
    baseline_only: int
    candidate_only: int
    neither: int
