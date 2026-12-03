"""Percentiles with linear interpolation."""

import math
from collections.abc import Sequence


class Percentiles:
    @staticmethod
    def of(values: Sequence[float], q: float) -> float:
        """Percentile ``q`` (0..100) with linear interpolation between ranks."""
        if not values:
            raise ValueError("percentile of an empty sequence")
        ordered = sorted(values)
        position = (len(ordered) - 1) * q / 100.0
        lower, upper = math.floor(position), math.ceil(position)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    @classmethod
    def summary(cls, values: Sequence[float]) -> dict[str, float]:
        """p50, p95 and p99 of the values."""
        return {f"p{q}": cls.of(values, q) for q in (50, 95, 99)}
