import random

import pytest

from llmops_common.stats.paired import PairedDifference
from llmops_common.stats.proportions import WilsonScore
from llmops_common.stats.significance import HolmCorrection, McNemarTest


class TestWilsonScoreInterval:
    def test_matches_reference_value_for_1_of_2(self):
        # Reference values computed independently from the closed-form
        # Wilson formula (Wikipedia: "Wilson score interval").
        result = WilsonScore.interval(1, 2, confidence=0.95)

        assert result.proportion == pytest.approx(0.5)
        assert result.lower == pytest.approx(0.09453, abs=1e-4)
        assert result.upper == pytest.approx(0.90547, abs=1e-4)
        assert result.n == 2

    def test_matches_reference_value_for_95_of_100(self):
        result = WilsonScore.interval(95, 100, confidence=0.95)

        assert result.proportion == pytest.approx(0.95)
        assert result.lower == pytest.approx(0.88825, abs=1e-4)
        assert result.upper == pytest.approx(0.97846, abs=1e-4)

    def test_matches_reference_value_at_99_percent_confidence(self):
        result = WilsonScore.interval(80, 100, confidence=0.99)

        assert result.lower == pytest.approx(0.67983, abs=1e-4)
        assert result.upper == pytest.approx(0.88284, abs=1e-4)

    def test_zero_successes_stays_within_valid_bounds(self):
        result = WilsonScore.interval(0, 10, confidence=0.95)

        assert result.proportion == 0.0
        assert result.lower == pytest.approx(0.0, abs=1e-9)
        assert result.upper == pytest.approx(0.27753, abs=1e-4)

    def test_rejects_zero_total(self):
        with pytest.raises(ValueError):
            WilsonScore.interval(0, 0)

    def test_rejects_successes_greater_than_total(self):
        with pytest.raises(ValueError):
            WilsonScore.interval(11, 10)


class TestFormatProportionWithCi:
    def test_formats_with_percentage_ci_and_n(self):
        formatted = WilsonScore.format(95, 100)

        assert formatted == "95.0% (Wilson 95% CI: [88.8, 97.8], n=100)"


class TestMcNemarTest:
    def test_matches_classic_worked_example_chi2_path(self):
        # Classic McNemar worked example (Wikipedia: "McNemar's test"),
        # discordant pairs b=121, c=59 -- well above the exact-test
        # threshold, so this exercises the continuity-corrected chi-square
        # path. Reference statistic/p-value computed independently from
        # the textbook formula: (|b-c|-1)^2 / (b+c), chi-square df=1.
        model_a_correct = [True] * 121 + [False] * 59
        model_b_correct = [False] * 121 + [True] * 59

        result = McNemarTest().run(model_a_correct, model_b_correct)

        assert result.method == "chi2"
        assert result.b == 121
        assert result.c == 59
        assert result.statistic == pytest.approx(20.6722, abs=1e-3)
        assert result.p_value == pytest.approx(5.4501e-06, rel=1e-3)
        assert result.effect_size == pytest.approx((121 - 59) / 180)

    def test_falls_back_to_exact_test_below_threshold(self):
        # b=3, c=9 -> 12 discordant pairs, below the default threshold of
        # 25, so the exact binomial test path should be used instead.
        # Reference p-value computed independently via scipy.stats.binomtest.
        model_a_correct = [True] * 3 + [False] * 9
        model_b_correct = [False] * 3 + [True] * 9

        result = McNemarTest().run(model_a_correct, model_b_correct)

        assert result.method == "exact"
        assert result.b == 3
        assert result.c == 9
        assert result.p_value == pytest.approx(0.14600, abs=1e-4)

    def test_no_discordant_pairs_is_not_significant(self):
        model_a_correct = [True, True, False, False]
        model_b_correct = [True, True, False, False]

        result = McNemarTest().run(model_a_correct, model_b_correct)

        assert result.p_value == 1.0
        assert result.effect_size == 0.0

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            McNemarTest().run([True, False], [True])


class TestHolmCorrection:
    def test_matches_known_worked_example(self):
        # Standard Holm step-down worked example: p-values already sorted
        # ascending, m=4. Adjusted p-value for rank i (1-indexed) is
        # max_{j<=i} (m - j + 1) * p_(j), capped at 1, enforced non-decreasing.
        p_values = [0.01, 0.02, 0.03, 0.20]

        result = HolmCorrection(alpha=0.05).apply(p_values)

        assert result.adjusted_p_values[0] == pytest.approx(0.04)  # 4 * 0.01
        assert result.adjusted_p_values[1] == pytest.approx(0.06)  # 3 * 0.02
        assert result.adjusted_p_values[2] == pytest.approx(0.06)  # max(0.06, 2*0.03)
        assert result.adjusted_p_values[3] == pytest.approx(0.20)  # 1 * 0.20
        assert result.rejected == [True, False, False, False]

    def test_preserves_input_order_when_unsorted(self):
        p_values = [0.20, 0.01, 0.03, 0.02]

        result = HolmCorrection(alpha=0.05).apply(p_values)

        assert result.adjusted_p_values[1] == pytest.approx(0.04)  # smallest p-value
        assert result.rejected[1] is True
        assert result.rejected[0] is False

    def test_empty_input_returns_empty_result(self):
        result = HolmCorrection().apply([])

        assert result.rejected == []
        assert result.adjusted_p_values == []


class TestDeprecatedAliases:
    """The labs still import the old names until phase C."""

    def test_old_names_still_work(self):
        from llmops_common.stats.proportions import (
            format_proportion_with_ci,
            wilson_score_interval,
        )
        from llmops_common.stats.significance import mcnemar_test

        assert wilson_score_interval(95, 100) == WilsonScore.interval(95, 100)
        assert format_proportion_with_ci(95, 100) == WilsonScore.format(95, 100)
        assert mcnemar_test([True, False], [False, True]).method == "exact"


class TestPairedDifference:
    def test_interval_counts_the_cells(self):
        baseline = [True] * 30 + [True] * 6 + [False] * 2 + [False] * 12
        candidate = [True] * 30 + [False] * 6 + [True] * 2 + [False] * 12
        interval = PairedDifference.interval(baseline, candidate)

        assert (interval.both, interval.baseline_only) == (30, 6)
        assert (interval.candidate_only, interval.neither) == (2, 12)
        assert interval.difference == pytest.approx(-4 / 50)
        assert -1 <= interval.lower < interval.difference < interval.upper <= 1

    def test_interval_covers_the_true_difference(self):
        # Simulated pairs: P(baseline) = 0.8, P(candidate) = 0.75.
        rng = random.Random(1)
        hits = 0
        for _ in range(1000):
            baseline, candidate = [], []
            for _ in range(60):
                base = rng.random() < 0.8
                cand = rng.random() < (0.9 if base else 0.15)
                baseline.append(base)
                candidate.append(cand)
            interval = PairedDifference.interval(baseline, candidate)
            hits += interval.lower <= -0.05 <= interval.upper
        assert 0.93 <= hits / 1000 <= 0.97

    def test_needed_n_is_none_when_worse_than_the_margin(self):
        interval = PairedDifference.interval([True] * 40, [False] * 10 + [True] * 30)
        assert PairedDifference.needed_n(interval, 0.05) is None

    def test_bad_input(self):
        with pytest.raises(ValueError):
            PairedDifference.interval([], [])
        with pytest.raises(ValueError):
            PairedDifference.interval([True], [True, False])
