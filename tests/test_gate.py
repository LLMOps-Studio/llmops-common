import pytest

from llmops_common.stats.gate import (
    Verdict,
    decide,
    latency_check,
    non_inferiority_checks,
    percentile,
    rate_check,
)


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_rate_uses_lower_wilson_bound():
    # 29/30 = 0.967, but the lower 95% bound is about 0.83.
    assert rate_check("schema", 29, 30, min_ci_lower=0.9).verdict is Verdict.FAIL
    assert rate_check("schema", 199, 200, min_ci_lower=0.95).verdict is Verdict.PASS


def test_rate_small_n_is_not_enough_data():
    r = rate_check("schema", 10, 10, min_ci_lower=0.9, min_n=30)
    assert r.verdict is Verdict.NOT_ENOUGH_DATA
    assert r.details["min_n"] == 30


def test_latency_p95():
    slow_tail = [0.5] * 90 + [3.0] * 10
    assert latency_check("lat", slow_tail, p95_max_s=2.0).verdict is Verdict.FAIL
    assert latency_check("lat", [0.5] * 100, p95_max_s=2.0).verdict is Verdict.PASS
    assert latency_check("lat", [0.5] * 5, 2.0).verdict is Verdict.NOT_ENOUGH_DATA


def test_candidate_significantly_worse_fails():
    base = [True] * 60
    cand = [False] * 20 + [True] * 40
    (r,) = non_inferiority_checks({"exact": base}, {"exact": cand})
    assert r.verdict is Verdict.FAIL
    assert r.details["direction"] == "worse"


def test_candidate_better_is_not_a_failure():
    base = [False] * 20 + [True] * 40
    cand = [True] * 60
    (r,) = non_inferiority_checks({"exact": base}, {"exact": cand})
    assert r.verdict is Verdict.PASS


def test_holm_applies_across_metrics():
    base = [True] * 40
    # 6 discordant pairs: exact p ~ 0.03 alone, but not after Holm with 2 metrics.
    cand = [False] * 6 + [True] * 34
    single = non_inferiority_checks({"a": base}, {"a": cand})
    double = non_inferiority_checks({"a": base, "b": base}, {"a": cand, "b": cand})
    assert single[0].verdict is Verdict.FAIL
    assert all(r.verdict is Verdict.PASS for r in double)


def test_decide_priority():
    p = rate_check("x", 200, 200, 0.9)
    f = rate_check("y", 0, 200, 0.9)
    s = rate_check("z", 1, 1, 0.9)
    assert decide([p]).verdict is Verdict.PASS
    assert decide([p, s]).verdict is Verdict.NOT_ENOUGH_DATA
    assert decide([p, s, f]).verdict is Verdict.FAIL
    assert decide([]).verdict is Verdict.NOT_ENOUGH_DATA
    assert decide([p]).exit_code == 0 and decide([p, s]).exit_code == 1
