"""Result models of the release gate."""

from enum import Enum
from typing import Any

from pydantic import BaseModel


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_ENOUGH_DATA = "NOT_ENOUGH_DATA"


class CheckResult(BaseModel):
    """The result of one gate check."""

    name: str
    kind: str
    verdict: Verdict
    n: int
    observed: float | None = None
    threshold: float | None = None
    details: dict[str, Any] = {}


class GateDecision(BaseModel):
    """The combined verdict of all checks of one gate run."""

    verdict: Verdict
    checks: list[CheckResult]

    @property
    def exit_code(self) -> int:
        """0 for PASS; 1 for FAIL and NOT_ENOUGH_DATA (CI blocks both)."""
        return 0 if self.verdict is Verdict.PASS else 1
