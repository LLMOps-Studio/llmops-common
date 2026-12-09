"""Models of the LLM-as-a-judge evaluator."""

from pydantic import BaseModel, Field


class JudgeUsage(BaseModel):
    """The calls of a judge model: a cost of the evaluation, kept apart from
    the calls of the model under test."""

    model: str
    calls: int = 0
    latencies_s: list[float] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
