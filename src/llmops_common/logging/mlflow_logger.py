import mlflow
import time
from typing import Dict, Any, Optional
from llmops_common.config.settings import settings

class MLflowLogger:
    """
    Standardized MLflow tracking for LLM interactions.
    Logs prompts, responses, model hyperparameters, and latency.
    """
    def __init__(self, tracking_uri: Optional[str] = None, experiment_name: Optional[str] = None):
        self.tracking_uri = tracking_uri or settings.MLFLOW_TRACKING_URI
        self.experiment_name = experiment_name or settings.MLFLOW_DEFAULT_EXPERIMENT
        self.active_run = None
        self.start_time = None
        
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            
            mlflow.autolog(disable=True)
            
        except Exception as e:
            print(f"[MLflowLogger Error] MLflow connection failed: {e}")

    def start_trace(self, run_name: Optional[str] = None):
        """Starts an MLflow run and initializes the latency timer."""
        try:
            self.active_run = mlflow.start_run(run_name=run_name)
            self.start_time = time.time()
            return self.active_run
        except Exception as e:
            print(f"[MLflowLogger Warning] Could not start trace: {e}")
            return None

    def log_llm_call(self, model_name: str, prompt: str, response: str, config: Optional[Dict[str, Any]] = None):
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
        except Exception as e:
            print(f"[MLflowLogger Warning] Failed to log call data: {e}")

    def end_trace(self):
        """Ends the current MLflow run."""
        try:
            if self.active_run:
                mlflow.end_run()
                self.active_run = None
                self.start_time = None
        except Exception as e:
            print(f"[MLflowLogger Warning] Failed to end trace: {e}")