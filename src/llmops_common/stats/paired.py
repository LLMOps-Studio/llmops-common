"""Difference of two paired proportions: candidate vs baseline on the same items."""

import math
from collections.abc import Sequence

from scipy.stats import norm

from .models import PairedDifferenceInterval


class PairedDifference:
    """Newcombe's hybrid score interval for a paired difference (method 10).

    Newcombe, R. G. (1998). Improved confidence intervals for the difference
    between binomial proportions based on paired data. Statistics in
    Medicine 17, 2635-2650.

    The interval combines the Wilson intervals of the two proportions with
    the correlation of the pairs. It stays inside [-1, 1] and behaves at
    small n and at rates near 0 or 1, where the Wald interval does not.
    """

    # Upper limit of the sample size search of ``needed_n``.
    MAX_N = 100_000

    @classmethod
    def interval(
        cls,
        baseline: Sequence[bool],
        candidate: Sequence[bool],
        confidence: float = 0.95,
    ) -> PairedDifferenceInterval:
        """Two-sided interval at ``confidence``. For a one-sided bound at
        level 1 - alpha, use ``confidence = 1 - 2 * alpha``."""
        if len(baseline) != len(candidate):
            raise ValueError("baseline and candidate differ in length")
        if not baseline:
            raise ValueError("no pairs")
        both = sum(1 for b, c in zip(baseline, candidate, strict=True) if b and c)
        base_only = sum(
            1 for b, c in zip(baseline, candidate, strict=True) if b and not c
        )
        cand_only = sum(
            1 for b, c in zip(baseline, candidate, strict=True) if c and not b
        )
        neither = len(baseline) - both - base_only - cand_only
        lower, upper = cls.bounds(both, cand_only, base_only, neither, confidence)
        return PairedDifferenceInterval(
            difference=(cand_only - base_only) / len(baseline),
            lower=lower,
            upper=upper,
            confidence=confidence,
            n=len(baseline),
            both=both,
            baseline_only=base_only,
            candidate_only=cand_only,
            neither=neither,
        )

    @classmethod
    def bounds(
        cls,
        both: float,
        candidate_only: float,
        baseline_only: float,
        neither: float,
        confidence: float,
    ) -> tuple[float, float]:
        """The interval from the four cell counts; counts may be fractions."""
        n = both + candidate_only + baseline_only + neither
        z = norm.ppf(1 - (1 - confidence) / 2)
        p_cand = (both + candidate_only) / n
        p_base = (both + baseline_only) / n
        l_cand, u_cand = cls._wilson(p_cand, n, z)
        l_base, u_base = cls._wilson(p_base, n, z)
        phi = cls._phi(both, candidate_only, baseline_only, neither)
        difference = p_cand - p_base
        below = math.sqrt(
            max(
                0.0,
                (p_cand - l_cand) ** 2
                - 2 * phi * (p_cand - l_cand) * (u_base - p_base)
                + (u_base - p_base) ** 2,
            )
        )
        above = math.sqrt(
            max(
                0.0,
                (u_cand - p_cand) ** 2
                - 2 * phi * (u_cand - p_cand) * (p_base - l_base)
                + (p_base - l_base) ** 2,
            )
        )
        return max(-1.0, difference - below), min(1.0, difference + above)

    @classmethod
    def needed_n(cls, interval: PairedDifferenceInterval, margin: float) -> int | None:
        """About how many items give a lower bound of at least ``-margin``
        when the four cells keep their observed shares. None when the
        observed difference is not better than ``-margin`` or no size up to
        MAX_N is enough."""
        if interval.difference <= -margin:
            return None
        shares = [
            cell / interval.n
            for cell in (
                interval.both,
                interval.candidate_only,
                interval.baseline_only,
                interval.neither,
            )
        ]

        def lower_at(size: int) -> float:
            cells = [share * size for share in shares]
            return cls.bounds(*cells, interval.confidence)[0]

        if lower_at(cls.MAX_N) < -margin:
            return None
        low, high = interval.n, cls.MAX_N
        while low < high:
            middle = (low + high) // 2
            if lower_at(middle) >= -margin:
                high = middle
            else:
                low = middle + 1
        return low

    @staticmethod
    def _wilson(p: float, n: float, z: float) -> tuple[float, float]:
        z2 = z * z
        denominator = 1 + z2 / n
        center = p + z2 / (2 * n)
        spread = z * math.sqrt(max(0.0, p * (1 - p) / n + z2 / (4 * n * n)))
        return (
            max(0.0, (center - spread) / denominator),
            min(1.0, (center + spread) / denominator),
        )

    @staticmethod
    def _phi(
        both: float, candidate_only: float, baseline_only: float, neither: float
    ) -> float:
        # Correlation of the pairs; 0 when a margin of the 2x2 table is empty.
        denominator = (
            (both + candidate_only)
            * (baseline_only + neither)
            * (both + baseline_only)
            * (candidate_only + neither)
        )
        if denominator <= 0:
            return 0.0
        return (both * neither - candidate_only * baseline_only) / math.sqrt(
            denominator
        )
