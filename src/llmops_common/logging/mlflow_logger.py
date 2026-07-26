import time
from typing import Any

import mlflow

from llmops_common.config.settings import settings


class MLflowLogger:
    """
    Standardized MLflow tracking for LLM interactions.
    Logs prompts, responses, model hyperparameters, and latency.
    """

    def __init__(
        self, tracking_uri: str | None = None, experiment_name: str | None = None
    ):
        self.tracking_uri = tracking_uri or settings.MLFLOW_TRACKING_URI
        self.experiment_name = experiment_name or settings.MLFLOW_DEFAULT_EXPERIMENT
        self.active_run = None
        self.start_time = None

        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)

            mlflow.autolog(disable=True)

        # A bad MLflow connection shouldn't crash the calling lab; log and continue.
        except Exception as e:  # noqa: BLE001
            print(f"[MLflowLogger Error] MLflow connection failed: {e}")

    def start_trace(self, run_name: str | None = None):
        """Starts an MLflow run and initializes the latency timer."""
        try:
            self.active_run = mlflow.start_run(run_name=run_name)
            self.start_time = time.time()
            return self.active_run
        # Caller should get None back on any failure, not an unhandled exception.
        except Exception as e:  # noqa: BLE001
            print(f"[MLflowLogger Warning] Could not start trace: {e}")
            return None

    def log_llm_call(
        self,
        model_name: str,
        prompt: str,
        response: str,
        config: dict[str, Any] | None = None,
    ):
        """Logs the model configuration, input prompt, and output response."""
        if not self.active_run:
            print("[MLflowLogger Warning] No active run. Call start_trace() first.")
            return
        try:
            mlflow.log_param("model_name", model_name)
            if config:
                mlflow.log_params(config)
            mlflow.log_text(prompt, "prompt.txt")
            mlflow.log_text(response, "response.txt")
            if self.start_time:
                latency = time.time() - self.start_time
                mlflow.log_metric("latency_seconds", latency)
        # A logging failure must never take down the caller's actual request path.
        except Exception as e:  # noqa: BLE001
            print(f"[MLflowLogger Warning] Failed to log call data: {e}")

    def end_trace(self):
        """Ends the current MLflow run."""
        try:
            if self.active_run:
                mlflow.end_run()
                self.active_run = None
                self.start_time = None
        # Ending a trace is best-effort cleanup, not worth crashing the caller over.
        except Exception as e:  # noqa: BLE001
            print(f"[MLflowLogger Warning] Failed to end trace: {e}")
