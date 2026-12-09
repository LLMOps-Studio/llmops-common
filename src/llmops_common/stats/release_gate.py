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
- Baseline comparison is a non-inferiority test on the same items. For each
  metric, the one-sided lower bound (level 1 - alpha) of the difference
  p_candidate - p_baseline (Newcombe's paired score interval) must be at
  least ``-margin``: the candidate is at most ``margin`` worse.
  - PASS: lower bound >= -margin.
  - FAIL: the observed difference is -margin or worse.
  - NOT_ENOUGH_DATA: fewer pairs than the minimum, or the observed
    difference is better than -margin but the interval is too wide to show
    it. ``details.n_needed`` says about how many items would be enough.
  Metrics combine by intersection-union: every metric must pass at its own
  alpha, so no multiplicity correction is necessary. The McNemar p-value is
  information only.
"""

from collections.abc import Mapping, Sequence

from .gate_models import CheckResult, GateDecision, Verdict
from .paired import PairedDifference
from .percentiles import Percentiles
from .proportions import WilsonScore
from .significance import McNemarTest


class ReleaseGate:
    def __init__(
        self,
        alpha: float = 0.05,
        confidence: float = 0.95,
        min_n_rate: int = 30,
        min_n_latency: int = 20,
        min_n_paired: int = 30,
        margin: float = 0.05,
    ) -> None:
        if not 0 <= margin < 1:
            raise ValueError("margin must be in [0, 1)")
        self.alpha = alpha
        self.confidence = confidence
        self.min_n_rate = min_n_rate
        self.min_n_latency = min_n_latency
        self.min_n_paired = min_n_paired
        self.margin = margin
        self._mcnemar = McNemarTest()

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
        """One non-inferiority check per metric.

        ``baseline[m][i]`` and ``candidate[m][i]`` are the pass/fail results
        of the same item ``i`` for metric ``m``.
        """
        results = []
        for metric in [m for m in candidate if m in baseline]:
            base, cand = baseline[metric], candidate[metric]
            if len(base) != len(cand):
                raise ValueError(
                    f"metric '{metric}': baseline and candidate differ in length"
                )
            if len(base) < self.min_n_paired:
                results.append(
                    self._not_enough_data(
                        self._paired_name(metric),
                        "paired",
                        len(base),
                        -self.margin,
                        self.min_n_paired,
                    )
                )
            else:
                results.append(self._paired_result(metric, base, cand))
        return results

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
        self, metric: str, base: Sequence[bool], cand: Sequence[bool]
    ) -> CheckResult:
        interval = PairedDifference.interval(base, cand, 1 - 2 * self.alpha)
        if interval.lower >= -self.margin:
            verdict = Verdict.PASS
        elif interval.difference <= -self.margin:
            verdict = Verdict.FAIL
        else:
            verdict = Verdict.NOT_ENOUGH_DATA
        mcnemar = self._mcnemar.run(base, cand)
        return CheckResult(
            name=self._paired_name(metric),
            kind="paired",
            verdict=verdict,
            n=interval.n,
            observed=interval.lower,
            threshold=-self.margin,
            details={
                "difference": interval.difference,
                "ci_lower": interval.lower,
                "ci_upper": interval.upper,
                "confidence": interval.confidence,
                "margin": self.margin,
                "alpha": self.alpha,
                "n_needed": (
                    PairedDifference.needed_n(interval, self.margin)
                    if verdict is Verdict.NOT_ENOUGH_DATA
                    else None
                ),
                "baseline_only": interval.baseline_only,
                "candidate_only": interval.candidate_only,
                "mcnemar_p_value": mcnemar.p_value,
                "direction": "worse" if interval.difference < 0 else "not_worse",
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
