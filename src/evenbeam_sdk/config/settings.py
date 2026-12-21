import os

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


def _configure_env():
    """
    Programmatically isolates system environments before module initialization.
    Eliminates third-party telemetry chatter and explicit tracking overrides.
    """
    os.environ["ANONYMIZED_TELEMETRY"] = "false"
    os.environ["MLFLOW_AUTOLOGGING_DISABLE"] = "true"
    # No usage data leaves the host by default (local-only deployments).
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("POSTHOG_DISABLED", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")


# Configure the environment before the settings object is created.
_configure_env()


class Settings(BaseModel):
    """Global configuration registry for all Evenbeam laboratory environments."""

    # LLM gateway. LLM_PROVIDER=openai sends calls to LLM_BASE_URL (OpenAI
    # format). LLM_API_KEY is sent as a Bearer token by every client, so that
    # Ollama-format calls through the gateway are also authenticated.
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")

    # Ollama (or the gateway's Ollama-compatible surface)
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11435")
    OLLAMA_DEFAULT_MODEL: str = os.getenv("OLLAMA_DEFAULT_MODEL", "phi3:latest")
    OLLAMA_TIMEOUT_SECONDS: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))

    # MLflow
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    MLFLOW_DEFAULT_EXPERIMENT: str = os.getenv(
        "MLFLOW_DEFAULT_EXPERIMENT", "evenbeam_labs"
    )

    # ChromaDB (container port; the host port is set in the platform .env)
    CHROMA_HOST: str = os.getenv("CHROMA_HOST", "localhost")
    CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))


settings = Settings()
