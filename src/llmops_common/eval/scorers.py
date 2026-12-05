"""Pass/fail scoring of one model answer against one expected output.

The scorer is chosen per suite, so the same code serves extraction,
classification and free-text QA datasets.
"""

import json
import re
from typing import Any

from .scorer_models import ScorerConfig


class AnswerScorer:
    def __init__(self, config: ScorerConfig) -> None:
        self.config = config

    def passes(self, answer: str, expected: str) -> bool:
        name = self.config.name
        if name == "contains":
            return expected.strip().lower() in answer.lower()
        if name == "exact":
            return answer.strip().lower() == expected.strip().lower()
        if name == "label_set":
            return self._label_set(answer, expected)
        if name == "regex":
            return self._regex(answer, expected)
        return self._json_field(answer, expected)

    def _label_set(self, answer: str, expected: str) -> bool:
        label = expected.strip()
        if not self.has_word(answer, label):
            return False
        others = [
            other for other in self.config.labels if other.lower() != label.lower()
        ]
        return not any(self.has_word(answer, other) for other in others)

    def _regex(self, answer: str, expected: str) -> bool:
        try:
            return re.search(self.config.pattern or expected, answer) is not None
        except re.error:
            return False

    def _json_field(self, answer: str, expected: str) -> bool:
        value = self.first_json_object(answer)
        if value is None or self.config.field not in value:
            return False
        return str(value[self.config.field]).strip().lower() == expected.strip().lower()

    @staticmethod
    def has_word(text: str, word: str) -> bool:
        pattern = rf"(?<!\w){re.escape(word)}(?!\w)"
        return re.search(pattern, text, re.IGNORECASE) is not None

    @staticmethod
    def first_json_object(answer: str) -> dict[str, Any] | None:
        """The JSON object in the answer, also inside a code fence or prose."""
        start, end = answer.find("{"), answer.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(answer[start : end + 1])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
