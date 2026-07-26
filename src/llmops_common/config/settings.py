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


# Sınıf oluşturulmadan önce ortamı temizle
_configure_env()


class Settings(BaseModel):
    """Global configuration registry for all LLMOps laboratory environments."""

    # Ollama
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11435")
    OLLAMA_DEFAULT_MODEL: str = os.getenv("OLLAMA_DEFAULT_MODEL", "phi3:latest")
    OLLAMA_TIMEOUT_SECONDS: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))

    # MLflow
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    MLFLOW_DEFAULT_EXPERIMENT: str = os.getenv(
        "MLFLOW_DEFAULT_EXPERIMENT", "llmops_labs"
    )

    # ChromaDB (BUG-01 Çözümü: Tüm portları 8000'de sabitledik)
    CHROMA_HOST: str = os.getenv("CHROMA_HOST", "localhost")
    CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))


settings = Settings()
