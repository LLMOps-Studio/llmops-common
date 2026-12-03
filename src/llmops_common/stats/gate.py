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

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import Enum

from pydantic import BaseModel

from .proportions import wilson_score_interval
from .significance import holm_correction, mcnemar_test


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_ENOUGH_DATA = "NOT_ENOUGH_DATA"


class CheckResult(BaseModel):
    name: str
    kind: str
    verdict: Verdict
    n: int
    observed: float | None = None
    threshold: float | None = None
    details: dict = {}


class GateDecision(BaseModel):
    verdict: Verdict
    checks: list[CheckResult]

    @property
    def exit_code(self) -> int:
        """0 for PASS; 1 for FAIL and NOT_ENOUGH_DATA (CI blocks both)."""
        return 0 if self.verdict is Verdict.PASS else 1


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation (q in 0..100)."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def rate_check(
    name: str,
    successes: int,
    total: int,
    min_ci_lower: float,
    min_n: int = 30,
    confidence: float = 0.95,
) -> CheckResult:
    """PASS when the lower Wilson bound is at least ``min_ci_lower``."""
    if total < min_n:
        return CheckResult(
            name=name,
            kind="rate",
            verdict=Verdict.NOT_ENOUGH_DATA,
            n=total,
            threshold=min_ci_lower,
            details={"min_n": min_n},
        )
    ci = wilson_score_interval(successes, total, confidence)
    ok = ci.lower >= min_ci_lower
    return CheckResult(
        name=name,
        kind="rate",
        verdict=Verdict.PASS if ok else Verdict.FAIL,
        n=total,
        observed=ci.lower,
        threshold=min_ci_lower,
        details={
            "proportion": ci.proportion,
            "ci_lower": ci.lower,
            "ci_upper": ci.upper,
            "confidence": confidence,
        },
    )


def latency_check(
    name: str,
    latencies_s: Sequence[float],
    p95_max_s: float,
    min_n: int = 20,
) -> CheckResult:
    """PASS when p95 latency is at most ``p95_max_s``."""
    n = len(latencies_s)
    if n < min_n:
        return CheckResult(
            name=name,
            kind="latency",
            verdict=Verdict.NOT_ENOUGH_DATA,
            n=n,
            threshold=p95_max_s,
            details={"min_n": min_n},
        )
    p95 = percentile(latencies_s, 95)
    return CheckResult(
        name=name,
        kind="latency",
        verdict=Verdict.PASS if p95 <= p95_max_s else Verdict.FAIL,
        n=n,
        observed=p95,
        threshold=p95_max_s,
        details={
            "p50": percentile(latencies_s, 50),
            "p95": p95,
            "p99": percentile(latencies_s, 99),
        },
    )


def non_inferiority_checks(
    baseline: Mapping[str, Sequence[bool]],
    candidate: Mapping[str, Sequence[bool]],
    alpha: float = 0.05,
    min_n: int = 30,
) -> list[CheckResult]:
    """Paired comparison per metric, Holm-corrected across metrics.

    ``baseline[m][i]`` and ``candidate[m][i]`` are the pass/fail results of
    the same item ``i`` for metric ``m``.
    """
    names = [m for m in candidate if m in baseline]
    results: dict[str, CheckResult] = {}
    tested: list[tuple[str, float, object]] = []
    for m in names:
        a, b = baseline[m], candidate[m]
        if len(a) != len(b):
            raise ValueError(f"metric '{m}': baseline and candidate differ in length")
        if len(a) < min_n:
            results[m] = CheckResult(
                name=f"vs_baseline:{m}",
                kind="paired",
                verdict=Verdict.NOT_ENOUGH_DATA,
                n=len(a),
                threshold=alpha,
                details={"min_n": min_n},
            )
            continue
        res = mcnemar_test(a, b)
        tested.append((m, res.p_value, res))

    holm = holm_correction([p for _, p, _ in tested], alpha)
    for (m, _, res), p_adj, rejected in zip(
        tested, holm.adjusted_p_values, holm.rejected, strict=True
    ):
        # effect_size > 0: more items where baseline passed and candidate failed.
        worse = rejected and res.effect_size > 0
        results[m] = CheckResult(
            name=f"vs_baseline:{m}",
            kind="paired",
            verdict=Verdict.FAIL if worse else Verdict.PASS,
            n=len(baseline[m]),
            observed=p_adj,
            threshold=alpha,
            details={
                "p_value": res.p_value,
                "p_adjusted": p_adj,
                "method": res.method,
                "baseline_only": res.b,
                "candidate_only": res.c,
                "effect_size": res.effect_size,
                "direction": "worse" if res.effect_size > 0 else "not_worse",
            },
        )
    return [results[m] for m in names]


def decide(checks: Sequence[CheckResult]) -> GateDecision:
    verdicts = {c.verdict for c in checks}
    if Verdict.FAIL in verdicts:
        v = Verdict.FAIL
    elif Verdict.NOT_ENOUGH_DATA in verdicts or not checks:
        v = Verdict.NOT_ENOUGH_DATA
    else:
        v = Verdict.PASS
    return GateDecision(verdict=v, checks=list(checks))
