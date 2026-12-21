"""Authentication for calls through evenbeam-gateway."""

from typing import Any

from evenbeam_sdk.config.settings import settings


class GatewayAuth:
    """Builds the gateway Authorization header from ``LLM_API_KEY``.

    Both the Ollama-format and the OpenAI-format clients send it, so every
    call through the gateway is linked to one team or agent. Without a key,
    no header is sent (direct Ollama access in local development).
    """

    SCHEME = "Bearer"

    @classmethod
    def headers(cls, api_key: str | None = None) -> dict[str, str]:
        key = api_key if api_key is not None else settings.LLM_API_KEY
        return {"Authorization": f"{cls.SCHEME} {key}"} if key else {}

    @classmethod
    def langchain_ollama_kwargs(cls) -> dict[str, Any]:
        """Keyword arguments for ``langchain_ollama.ChatOllama``.

        Usage: ``ChatOllama(model=..., base_url=..., **GatewayAuth.langchain_ollama_kwargs())``.
        """
        headers = cls.headers()
        return {"client_kwargs": {"headers": headers}} if headers else {}
