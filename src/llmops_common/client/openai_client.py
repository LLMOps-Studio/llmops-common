"""OpenAI-compatible chat client (the LLMOps gateway, vLLM, Groq, OpenAI).

``options`` accepts the Ollama option names that the labs already use, so a
lab can switch provider with only ``LLM_PROVIDER=openai``:
``num_predict`` -> ``max_tokens``; ``temperature``, ``top_p``, ``seed`` and
``stop`` pass through. Ollama-only options such as ``num_ctx`` are ignored.
"""

from typing import Any

import requests

from llmops_common.config.settings import settings

from .base import BaseLLMClient, auth_headers

_PASS = ("temperature", "top_p", "seed", "stop", "max_tokens", "response_format")


def to_openai_params(options: dict[str, Any] | None) -> dict[str, Any]:
    opts = dict(options or {})
    params = {k: opts[k] for k in _PASS if opts.get(k) is not None}
    if opts.get("num_predict") is not None and "max_tokens" not in params:
        params["max_tokens"] = opts["num_predict"]
    if opts.get("format") == "json":
        params["response_format"] = {"type": "json_object"}
    return params


class OpenAIClient(BaseLLMClient):
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout: int | None = None,
    ):
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.headers = auth_headers(api_key)
        self.default_model = default_model or settings.OLLAMA_DEFAULT_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT_SECONDS
        self.last_usage: dict[str, int] = {}

    def get_available_models(self) -> list[str]:
        try:
            r = requests.get(
                f"{self.base_url}/models", headers=self.headers, timeout=10
            )
            r.raise_for_status()
            return [m["id"] for m in r.json().get("data", [])]
        except requests.exceptions.RequestException as e:
            print(f"[OpenAIClient Warning] Could not list models: {e}")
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
            **to_openai_params(options),
        }
        r = requests.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        if r.status_code == 429:
            raise RuntimeError(f"Rate or token limit reached: {r.text[:200]}")
        r.raise_for_status()
        data = r.json()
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
