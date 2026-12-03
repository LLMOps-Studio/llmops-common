import os

from .base import BaseLLMClient
from .ollama_client import OllamaClient
from .openai_client import OpenAIClient


def get_llm_client() -> BaseLLMClient:
    """
    Factory method to instantiate the appropriate LLM client dynamically based on environment configuration.

    Returns:
        An instantiated object that strictly adheres to the BaseLLMClient interface.

    Raises:
        ValueError: If the configured provider is not supported by the system.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").lower().strip()

    if provider == "ollama":
        return OllamaClient()
    if provider in ("openai", "gateway"):
        return OpenAIClient()
    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. "
        "Valid options are 'ollama', 'openai' or 'gateway'."
    )
