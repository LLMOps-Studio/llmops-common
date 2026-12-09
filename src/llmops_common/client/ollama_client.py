from typing import Any

import requests

from llmops_common.config.settings import settings

from .auth import GatewayAuth
from .base import BaseLLMClient
from .models import TokenUsage


class OllamaClient(BaseLLMClient):
    """
    Ollama API Client optimized for local hardware constraints (e.g., 4GB VRAM limits).
    Implements the BaseLLMClient contract for standardized invocation.
    """

    def __init__(
        self,
        host: str | None = None,
        default_model: str | None = None,
        timeout: int | None = None,
    ):
        self.host = host or settings.OLLAMA_HOST
        self.default_model = default_model or settings.OLLAMA_DEFAULT_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT_SECONDS

        self.generate_endpoint = f"{self.host}/api/generate"
        self.chat_endpoint = f"{self.host}/api/chat"

        self.tags_endpoint = f"{self.host}/api/tags"
        self.pull_endpoint = f"{self.host}/api/pull"

        self.headers = GatewayAuth.headers()
        # Tokens of the latest generate() call.
        self.last_usage: TokenUsage | None = None

        self.default_options = {
            "temperature": 0.7,
            "num_ctx": 2048,
            "top_p": 0.9,
        }

    def get_available_models(self) -> list[str]:
        """Dynamically fetches the list of downloaded models from the Ollama registry."""
        try:
            response = requests.get(
                self.tags_endpoint, headers=self.headers, timeout=10
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            return [m["name"] for m in models]
        except requests.exceptions.RequestException as e:
            print(
                f"[OllamaClient Warning] Could not fetch models from {self.host}: {e}"
            )
            return []

    def pull_model(self, model_name: str) -> bool:
        """Pulls a model from the remote registry to the local VRAM/Disk."""
        if ":" not in model_name:
            model_name = f"{model_name}:latest"

        payload = {"name": model_name, "stream": False}
        try:
            # A model download can take a long time.
            response = requests.post(
                self.pull_endpoint, json=payload, headers=self.headers, timeout=1200
            )
            return response.status_code == 200
        except requests.exceptions.RequestException as e:
            print(f"[OllamaClient Error] Failed to pull model {model_name}: {e}")
            return False

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        """Sends a single prompt to the local Ollama instance."""
        target_model = model or self.default_model
        if ":" not in target_model:
            target_model = f"{target_model}:latest"

        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {**self.default_options, **(options or {})},
        }

        # Inject hardware management flags if provided (e.g., keep_alive)
        if "keep_alive" in kwargs:
            payload["keep_alive"] = kwargs["keep_alive"]

        try:
            response = requests.post(
                self.generate_endpoint,
                json=payload,
                headers=self.headers,
                timeout=self.timeout,
            )
            if response.status_code == 404:
                raise RuntimeError(
                    f"Model '{target_model}' not found in the local Ollama registry."
                )
            response.raise_for_status()
            body = response.json()
            self.last_usage = TokenUsage(
                prompt_tokens=body.get("prompt_eval_count"),
                completion_tokens=body.get("eval_count"),
            )
            return body.get("response", "")
        except requests.exceptions.RequestException as e:
            print(f"[OllamaClient Error] Generation failed: {e}")
            raise

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        options: dict[str, Any] | None = None,
        **kwargs,
    ) -> str:
        """Processes a conversational message chain locally."""
        target_model = model or self.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {**self.default_options, **(options or {})},
        }

        if "keep_alive" in kwargs:
            payload["keep_alive"] = kwargs["keep_alive"]

        try:
            response = requests.post(
                self.chat_endpoint,
                json=payload,
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "")
        except requests.exceptions.RequestException as e:
            print(f"[OllamaClient Error] Chat execution failed: {e}")
            raise

    def unload_model(self, model_name: str) -> bool:
        """
        Explicitly purges a model from VRAM to prevent Out-Of-Memory (OOM) faults
        during sequential testing of multiple architectures.
        """
        payload = {"model": model_name, "keep_alive": 0}
        try:
            response = requests.post(
                self.generate_endpoint, json=payload, headers=self.headers, timeout=10
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            print(
                f"[OllamaClient Warning] VRAM purge command failed for model: {model_name}"
            )
            return False
