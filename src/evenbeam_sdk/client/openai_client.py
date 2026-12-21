"""OpenAI-compatible chat client (the Evenbeam gateway, vLLM, Groq, OpenAI).

``options`` accepts the Ollama option names that the labs already use, so a
lab can switch provider with only ``LLM_PROVIDER=openai``:
``num_predict`` -> ``max_tokens``; ``temperature``, ``top_p``, ``seed`` and
``stop`` pass through. Ollama-only options such as ``num_ctx`` are ignored.
"""

from typing import Any

import requests

from evenbeam_sdk.config.settings import settings

from .auth import GatewayAuth
from .base import BaseLLMClient


class OpenAIClient(BaseLLMClient):
    # Option names that the OpenAI format accepts unchanged.
    FORWARDED_OPTIONS = (
        "temperature",
        "top_p",
        "seed",
        "stop",
        "max_tokens",
        "response_format",
    )

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout: int | None = None,
    ):
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.headers = GatewayAuth.headers(api_key)
        self.default_model = default_model or settings.OLLAMA_DEFAULT_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT_SECONDS
        self.last_usage: dict[str, int] = {}

    def get_available_models(self) -> list[str]:
        try:
            response = requests.get(
                f"{self.base_url}/models", headers=self.headers, timeout=10
            )
            response.raise_for_status()
            return [model["id"] for model in response.json().get("data", [])]
        except requests.exceptions.RequestException as exc:
            print(f"[OpenAIClient Warning] Could not list models: {exc}")
            return []

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        options: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": False,
            **self._to_openai_params(options),
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        if response.status_code == 429:
            raise RuntimeError(f"Rate or token limit reached: {response.text[:200]}")
        response.raise_for_status()
        data = response.json()
        self.last_usage = data.get("usage") or {}
        return (data["choices"][0].get("message") or {}).get("content") or ""

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        messages = []
        if system := kwargs.get("system"):
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, model=model, options=options)

    @classmethod
    def _to_openai_params(cls, options: dict[str, Any] | None) -> dict[str, Any]:
        """Map Ollama-style options to OpenAI request fields."""
        options = dict(options or {})
        params = {
            name: options[name]
            for name in cls.FORWARDED_OPTIONS
            if options.get(name) is not None
        }
        if options.get("num_predict") is not None and "max_tokens" not in params:
            params["max_tokens"] = options["num_predict"]
        if options.get("format") == "json":
            params["response_format"] = {"type": "json_object"}
        return params
