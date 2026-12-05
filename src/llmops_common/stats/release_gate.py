"""Release gate decisions built on the shared statistics.

A gate runs a set of checks on one agent version and returns one verdict:

- ``PASS``: every check passes.
- ``FAIL``: at least one check fails.
- ``NOT_ENOUGH_DATA``: no check fails, but at least one has fewer samples
  than its minimum ``n``. A small sample gives a wide confidence interval, so
  the gate does not claim PASS or FAIL. This prevents false alarms and
  false confidence when a suite is too small.

Rules:

- Rate checks use the lower Wilson bound, not the point estimate.
- Latency checks use p95 with linear interpolation, not the mean.
- Baseline comparison uses the paired McNemar test on the same items, with a
  Holm correction across all compared metrics. The candidate fails a metric
  only when it is significantly *worse* (non-inferiority direction).
"""

from collections.abc import Mapping, Sequence

from .gate_models import CheckResult, GateDecision, Verdict
from .models import McNemarResult
from .percentiles import Percentiles
from .proportions import WilsonScore
from .significance import HolmCorrection, McNemarTest


class ReleaseGate:
    def __init__(
        self,
        alpha: float = 0.05,
        confidence: float = 0.95,
        min_n_rate: int = 30,
        min_n_latency: int = 20,
        min_n_paired: int = 30,
    ) -> None:
        self.alpha = alpha
        self.confidence = confidence
        self.min_n_rate = min_n_rate
        self.min_n_latency = min_n_latency
        self.min_n_paired = min_n_paired
        self._mcnemar = McNemarTest()
        self._holm = HolmCorrection(alpha)

    def rate(
        self, name: str, successes: int, total: int, min_ci_lower: float
    ) -> CheckResult:
        """PASS when the lower Wilson bound is at least ``min_ci_lower``."""
        if total < self.min_n_rate:
            return self._not_enough_data(
                name, "rate", total, min_ci_lower, self.min_n_rate
            )
        interval = WilsonScore.interval(successes, total, self.confidence)
        passed = interval.lower >= min_ci_lower
        return CheckResult(
            name=name,
            kind="rate",
            verdict=Verdict.PASS if passed else Verdict.FAIL,
            n=total,
            observed=interval.lower,
            threshold=min_ci_lower,
            details={
                "proportion": interval.proportion,
                "ci_lower": interval.lower,
                "ci_upper": interval.upper,
                "confidence": self.confidence,
            },
        )

    def latency(
        self, name: str, latencies_s: Sequence[float], p95_max_s: float
    ) -> CheckResult:
        """PASS when p95 latency is at most ``p95_max_s``."""
        n = len(latencies_s)
        if n < self.min_n_latency:
            return self._not_enough_data(
                name, "latency", n, p95_max_s, self.min_n_latency
            )
        summary = Percentiles.summary(latencies_s)
        return CheckResult(
            name=name,
            kind="latency",
            verdict=Verdict.PASS if summary["p95"] <= p95_max_s else Verdict.FAIL,
            n=n,
            observed=summary["p95"],
            threshold=p95_max_s,
            details=summary,
        )

    def non_inferiority(
        self,
        baseline: Mapping[str, Sequence[bool]],
        candidate: Mapping[str, Sequence[bool]],
    ) -> list[CheckResult]:
        """Paired comparison per metric, Holm-corrected across metrics.

        ``baseline[m][i]`` and ``candidate[m][i]`` are the pass/fail results
        of the same item ``i`` for metric ``m``.
        """
        metrics = [m for m in candidate if m in baseline]
        results: dict[str, CheckResult] = {}
        tested: dict[str, McNemarResult] = {}
        for metric in metrics:
            base, cand = baseline[metric], candidate[metric]
            if len(base) != len(cand):
                raise ValueError(
                    f"metric '{metric}': baseline and candidate differ in length"
                )
            if len(base) < self.min_n_paired:
                results[metric] = self._not_enough_data(
                    self._paired_name(metric),
                    "paired",
                    len(base),
                    self.alpha,
                    self.min_n_paired,
                )
            else:
                tested[metric] = self._mcnemar.run(base, cand)

        holm = self._holm.apply([test.p_value for test in tested.values()])
        for (metric, test), p_adjusted, rejected in zip(
            tested.items(), holm.adjusted_p_values, holm.rejected, strict=True
        ):
            results[metric] = self._paired_result(
                metric, test, p_adjusted, rejected, len(baseline[metric])
            )
        return [results[metric] for metric in metrics]

    @staticmethod
    def decide(checks: Sequence[CheckResult]) -> GateDecision:
        """FAIL beats NOT_ENOUGH_DATA beats PASS. No checks: NOT_ENOUGH_DATA."""
        verdicts = {check.verdict for check in checks}
        if Verdict.FAIL in verdicts:
            verdict = Verdict.FAIL
        elif Verdict.NOT_ENOUGH_DATA in verdicts or not checks:
            verdict = Verdict.NOT_ENOUGH_DATA
        else:
            verdict = Verdict.PASS
        return GateDecision(verdict=verdict, checks=list(checks))

    def _paired_result(
        self,
        metric: str,
        test: McNemarResult,
        p_adjusted: float,
        rejected: bool,
        n: int,
    ) -> CheckResult:
        # effect_size > 0: more items where the baseline passed and the
        # candidate failed than the opposite.
        worse = test.effect_size > 0
        return CheckResult(
            name=self._paired_name(metric),
            kind="paired",
            verdict=Verdict.FAIL if rejected and worse else Verdict.PASS,
            n=n,
            observed=p_adjusted,
            threshold=self.alpha,
            details={
                "p_value": test.p_value,
                "p_adjusted": p_adjusted,
                "method": test.method,
                "baseline_only": test.b,
                "candidate_only": test.c,
                "effect_size": test.effect_size,
                "direction": "worse" if worse else "not_worse",
            },
        )

    @staticmethod
    def _paired_name(metric: str) -> str:
        return f"vs_baseline:{metric}"

    @staticmethod
    def _not_enough_data(
        name: str, kind: str, n: int, threshold: float, min_n: int
    ) -> CheckResult:
        return CheckResult(
            name=name,
            kind=kind,
            verdict=Verdict.NOT_ENOUGH_DATA,
            n=n,
            threshold=threshold,
            details={"min_n": min_n},
        )
