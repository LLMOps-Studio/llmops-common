"""Models of the LLM clients."""

from pydantic import BaseModel


class TokenUsage(BaseModel):
    """Tokens of one call, as the server reports them; None when it does not."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
