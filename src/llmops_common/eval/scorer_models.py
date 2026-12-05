"""Config of the answer scorers."""

import re
from typing import Literal

from pydantic import BaseModel, model_validator

ScorerName = Literal["contains", "exact", "label_set", "regex", "json_field"]


class ScorerConfig(BaseModel):
    """Scorer choice and its options.

    - ``contains``: the expected output occurs in the answer (case-insensitive).
    - ``exact``: the answer equals the expected output after trimming
      whitespace (case-insensitive).
    - ``label_set``: the expected label occurs in the answer and no other
      label from ``labels`` occurs (case-insensitive, whole words).
    - ``regex``: ``pattern`` matches the answer. If ``pattern`` is empty,
      the expected output is used as the pattern.
    - ``json_field``: the answer holds a JSON object and ``field`` equals
      the expected output (compared as trimmed, case-insensitive strings).
    """

    name: ScorerName = "contains"
    labels: list[str] = []
    pattern: str = ""
    field: str = ""

    @model_validator(mode="after")
    def _check_options(self) -> "ScorerConfig":
        if self.name == "label_set" and not self.labels:
            raise ValueError("scorer 'label_set' needs a non-empty 'labels' list")
        if self.name == "json_field" and not self.field:
            raise ValueError("scorer 'json_field' needs 'field'")
        if self.name == "regex" and self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as error:
                raise ValueError(f"invalid regex pattern: {error}") from error
        return self
