import math

from pydantic import BaseModel
from scipy.stats import norm


class WilsonInterval(BaseModel):
    """A Wilson score confidence interval for a binomial proportion."""

    proportion: float
    lower: float
    upper: float
    confidence: float
    n: int


def wilson_score_interval(
    successes: int, total: int, confidence: float = 0.95
) -> WilsonInterval:
    """
    Wilson score interval for a binomial proportion (successes out of total).

    Use this instead of a bare percentage for any pass/success rate -- it
    stays well-behaved at the small sample sizes and near-0%/100% rates
    typical of a single batch evaluation run, unlike the naive normal
    approximation.

    Raises:
        ValueError: if total is 0, or successes is outside [0, total].
    """
    if total <= 0:
        raise ValueError("total must be > 0")
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")

    p_hat = successes / total
    z = norm.ppf(1 - (1 - confidence) / 2)
    z2 = z * z

    denominator = 1 + z2 / total
    center = p_hat + z2 / (2 * total)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / total + z2 / (4 * total**2))

    lower = (center - spread) / denominator
    upper = (center + spread) / denominator

    return WilsonInterval(
        proportion=p_hat,
        lower=max(0.0, lower),
        upper=min(1.0, upper),
        confidence=confidence,
        n=total,
    )


def format_proportion_with_ci(
    successes: int, total: int, confidence: float = 0.95
) -> str:
    """
    Format a proportion with its Wilson confidence interval for display,
    e.g. "95.0% (Wilson 95% CI: [88.8, 98.0], n=100)". Any success rate
    reported to a user or logged to MLflow should go through this rather
    than a bare percentage, so the sample size is never lost.
    """
    interval = wilson_score_interval(successes, total, confidence)
    return (
        f"{interval.proportion * 100:.1f}% "
        f"(Wilson {confidence * 100:.0f}% CI: "
        f"[{interval.lower * 100:.1f}, {interval.upper * 100:.1f}], n={total})"
    )
