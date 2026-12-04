import pytest
from pydantic import ValidationError

from llmops_common.eval.scorer_models import ScorerConfig
from llmops_common.eval.scorers import AnswerScorer


class TestAnswerScorer:
    @pytest.mark.parametrize(
        ("config", "answer", "expected", "passes"),
        [
            ({"name": "contains"}, "The answer is Paris.", "paris", True),
            ({"name": "contains"}, "Lyon", "Paris", False),
            ({"name": "exact"}, "  Paris \n", "paris", True),
            ({"name": "exact"}, "Paris, France", "Paris", False),
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "refund",
                "refund",
                True,
            ),
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "refund or no_refund",
                "refund",
                False,
            ),
            # "refund" inside "no_refund" is not a whole word.
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "no_refund",
                "refund",
                False,
            ),
            ({"name": "regex", "pattern": r"^\d{4}-\d{2}$"}, "2026-12", "", True),
            ({"name": "regex"}, "order 42 shipped", r"\b42\b", True),
            (
                {"name": "json_field", "field": "label"},
                '```json\n{"label": "Refund"}\n```',
                "refund",
                True,
            ),
            ({"name": "json_field", "field": "label"}, '{"other": 1}', "refund", False),
            ({"name": "json_field", "field": "label"}, "not json", "refund", False),
        ],
    )
    def test_scorers(self, config, answer, expected, passes):
        assert AnswerScorer(ScorerConfig(**config)).passes(answer, expected) is passes

    def test_invalid_regex_in_expected_fails_instead_of_raising(self):
        assert AnswerScorer(ScorerConfig(name="regex")).passes("abc", "(") is False

    @pytest.mark.parametrize(
        "config",
        [
            {"name": "label_set"},
            {"name": "json_field"},
            {"name": "regex", "pattern": "("},
        ],
    )
    def test_config_rejects_missing_options(self, config):
        with pytest.raises(ValidationError):
            ScorerConfig(**config)
