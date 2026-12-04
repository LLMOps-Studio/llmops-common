"""Paired significance tests and multiple-comparison correction."""

from collections.abc import Sequence

from scipy.stats import binomtest, chi2

from .models import HolmCorrectionResult, McNemarResult


class McNemarTest:
    """Paired McNemar's test: are two models different on the same test set?

    Use this, not an independent-samples test, whenever both models are
    scored on identical inputs, e.g. two fine-tune versions on one golden
    dataset.

    Only the discordant pairs matter: b (model_a right, model_b wrong) and
    c (model_a wrong, model_b right). Items where both agree carry no
    information about which model is better.

    Below ``exact_threshold`` discordant pairs (default 25, the standard
    guidance for when the chi-square approximation becomes unreliable) the
    exact binomial test is used; otherwise the continuity-corrected
    chi-square statistic.
    """

    def __init__(self, exact_threshold: int = 25) -> None:
        self.exact_threshold = exact_threshold

    def run(
        self, model_a_correct: Sequence[bool], model_b_correct: Sequence[bool]
    ) -> McNemarResult:
        """Run the test.

        Raises:
            ValueError: if the two sequences have different lengths.
        """
        if len(model_a_correct) != len(model_b_correct):
            raise ValueError(
                "model_a_correct and model_b_correct must be the same length"
            )

        pairs = list(zip(model_a_correct, model_b_correct))
        b = sum(1 for a_ok, b_ok in pairs if a_ok and not b_ok)
        c = sum(1 for a_ok, b_ok in pairs if not a_ok and b_ok)
        n_discordant = b + c

        if n_discordant == 0:
            return McNemarResult(
                statistic=0.0, p_value=1.0, method="exact", b=b, c=c, effect_size=0.0
            )

        effect_size = (b - c) / n_discordant

        if n_discordant < self.exact_threshold:
            exact = binomtest(min(b, c), n_discordant, p=0.5, alternative="two-sided")
            return McNemarResult(
                statistic=float(min(b, c)),
                p_value=exact.pvalue,
                method="exact",
                b=b,
                c=c,
                effect_size=effect_size,
            )

        statistic = (abs(b - c) - 1) ** 2 / n_discordant
        return McNemarResult(
            statistic=statistic,
            p_value=float(1 - chi2.cdf(statistic, df=1)),
            method="chi2",
            b=b,
            c=c,
            effect_size=effect_size,
        )


class HolmCorrection:
    """Holm-Bonferroni step-down correction for comparisons run at once.

    Example: several model or prompt variants, each compared against one
    baseline. Less conservative than a flat Bonferroni correction while
    still controlling the family-wise error rate.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def apply(self, p_values: Sequence[float]) -> HolmCorrectionResult:
        """Adjusted p-values and rejections, in the order of ``p_values``."""
        m = len(p_values)
        if m == 0:
            return HolmCorrectionResult(rejected=[], adjusted_p_values=[])

        order = sorted(range(m), key=lambda index: p_values[index])
        adjusted_p_values = [0.0] * m
        running_max = 0.0
        for rank, index in enumerate(order):
            running_max = max(running_max, (m - rank) * p_values[index])
            adjusted_p_values[index] = min(running_max, 1.0)

        return HolmCorrectionResult(
            rejected=[p <= self.alpha for p in adjusted_p_values],
            adjusted_p_values=adjusted_p_values,
        )


# Deprecated names. The labs still import them; they move to the classes in
# phase C and these aliases are then removed.
mcnemar_test = McNemarTest().run

__all__ = [
    "HolmCorrection",
    "HolmCorrectionResult",
    "McNemarResult",
    "McNemarTest",
    "mcnemar_test",
]
