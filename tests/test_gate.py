import pytest

from llmops_common.stats.gate_models import Verdict
from llmops_common.stats.percentiles import Percentiles
from llmops_common.stats.release_gate import ReleaseGate


@pytest.fixture
def gate() -> ReleaseGate:
    return ReleaseGate()


def test_percentile_interpolates():
    assert Percentiles.of([1, 2, 3, 4], 50) == 2.5
    assert Percentiles.of([5], 95) == 5
    assert Percentiles.summary([1.0] * 10) == {"p50": 1.0, "p95": 1.0, "p99": 1.0}
    with pytest.raises(ValueError):
        Percentiles.of([], 50)


def test_rate_uses_lower_wilson_bound(gate):
    # 29/30 = 0.967, but the lower 95% bound is about 0.83.
    assert gate.rate("schema", 29, 30, min_ci_lower=0.9).verdict is Verdict.FAIL
    assert gate.rate("schema", 199, 200, min_ci_lower=0.95).verdict is Verdict.PASS


def test_rate_small_n_is_not_enough_data(gate):
    result = gate.rate("schema", 10, 10, min_ci_lower=0.9)
    assert result.verdict is Verdict.NOT_ENOUGH_DATA
    assert result.details["min_n"] == 30


def test_latency_p95(gate):
    slow_tail = [0.5] * 90 + [3.0] * 10
    assert gate.latency("lat", slow_tail, p95_max_s=2.0).verdict is Verdict.FAIL
    assert gate.latency("lat", [0.5] * 100, p95_max_s=2.0).verdict is Verdict.PASS
    assert gate.latency("lat", [0.5] * 5, 2.0).verdict is Verdict.NOT_ENOUGH_DATA


def test_candidate_worse_than_the_margin_fails(gate):
    baseline = [True] * 60
    candidate = [False] * 20 + [True] * 40
    (result,) = gate.non_inferiority({"exact": baseline}, {"exact": candidate})
    assert result.verdict is Verdict.FAIL
    assert result.threshold == -0.05
    assert result.details["difference"] == pytest.approx(-1 / 3)
    assert result.details["n_needed"] is None
    assert result.details["mcnemar_p_value"] < 0.001


def test_candidate_better_passes(gate):
    baseline = [False] * 20 + [True] * 40
    candidate = [True] * 60
    (result,) = gate.non_inferiority({"exact": baseline}, {"exact": candidate})
    assert result.verdict is Verdict.PASS
    assert result.observed == result.details["ci_lower"] > -0.05


def test_equal_versions_need_enough_items(gate):
    # 40 equal pairs cannot show "at most 5 points worse" at 95 %.
    (small,) = gate.non_inferiority({"a": [True] * 40}, {"a": [True] * 40})
    assert small.verdict is Verdict.NOT_ENOUGH_DATA
    # z^2 (1 - margin) / margin with z = 1.645: about 52 items.
    assert small.details["n_needed"] == 52
    (large,) = gate.non_inferiority({"a": [True] * 60}, {"a": [True] * 60})
    assert large.verdict is Verdict.PASS


def test_metrics_combine_by_intersection_union(gate):
    same = [True] * 200
    worse = [False] * 30 + [True] * 170
    results = gate.non_inferiority(
        {"a": same, "b": same, "c": same}, {"a": same, "b": worse, "c": same}
    )
    assert [result.verdict for result in results] == [
        Verdict.PASS,
        Verdict.FAIL,
        Verdict.PASS,
    ]
    assert ReleaseGate.decide(results).verdict is Verdict.FAIL


def test_margin_moves_the_line():
    baseline = [True] * 200
    candidate = [False] * 6 + [True] * 194  # 3 points worse
    strict = ReleaseGate(margin=0.01).non_inferiority({"a": baseline}, {"a": candidate})
    loose = ReleaseGate(margin=0.10).non_inferiority({"a": baseline}, {"a": candidate})
    assert strict[0].verdict is Verdict.FAIL
    assert loose[0].verdict is Verdict.PASS
    with pytest.raises(ValueError):
        ReleaseGate(margin=1.0)


def test_paired_small_n_and_length_mismatch(gate):
    (result,) = gate.non_inferiority({"a": [True] * 5}, {"a": [True] * 5})
    assert result.verdict is Verdict.NOT_ENOUGH_DATA
    assert result.details["min_n"] == 30
    with pytest.raises(ValueError):
        gate.non_inferiority({"a": [True] * 40}, {"a": [True] * 39})


def test_decide_priority(gate):
    passed = gate.rate("x", 200, 200, 0.9)
    failed = gate.rate("y", 0, 200, 0.9)
    small = gate.rate("z", 1, 1, 0.9)
    assert ReleaseGate.decide([passed]).verdict is Verdict.PASS
    assert ReleaseGate.decide([passed, small]).verdict is Verdict.NOT_ENOUGH_DATA
    assert ReleaseGate.decide([passed, small, failed]).verdict is Verdict.FAIL
    assert ReleaseGate.decide([]).verdict is Verdict.NOT_ENOUGH_DATA
    assert ReleaseGate.decide([passed]).exit_code == 0
    assert ReleaseGate.decide([passed, small]).exit_code == 1
