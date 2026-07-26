from unittest.mock import MagicMock, patch

import pytest

from llmops_common.logging.mlflow_logger import MLflowLogger


@pytest.fixture
def mlflow_logger():
    """Fixture to initialize MLflowLogger with custom test configurations."""
    with patch("mlflow.set_tracking_uri"), patch("mlflow.set_experiment"):
        logger = MLflowLogger(
            tracking_uri="http://localhost:5000", experiment_name="test_experiment"
        )
        return logger


def test_logger_initialization(mlflow_logger):
    """Test if the logger properties are correctly mapped on init."""
    assert mlflow_logger.tracking_uri == "http://localhost:5000"
    assert mlflow_logger.experiment_name == "test_experiment"
    assert mlflow_logger.active_run is None
    assert mlflow_logger.start_time is None


@patch("mlflow.start_run")
def test_start_trace(mock_start_run, mlflow_logger):
    """Test if a trace/run session starts correctly and initializes the timer."""
    mock_run = MagicMock()
    mock_start_run.return_value = mock_run

    run = mlflow_logger.start_trace(run_name="unit_test_run")

    assert run is not None
    assert mlflow_logger.active_run == mock_run
    assert mlflow_logger.start_time is not None
    mock_start_run.assert_called_once_with(run_name="unit_test_run")


@patch("mlflow.log_metric")
@patch("mlflow.log_text")
@patch("mlflow.log_params")
@patch("mlflow.log_param")
def test_log_llm_call(
    mock_log_param, mock_log_params, mock_log_text, mock_log_metric, mlflow_logger
):
    """Test if parameters, metrics, and text artifacts are logged properly during a run."""
    # Setup active run state manually
    mlflow_logger.active_run = MagicMock()
    mlflow_logger.start_time = 1000.0  # Simulated timestamp

    config_data = {"temperature": 0.7}

    with patch("time.time", return_value=1002.5):  # Simulate 2.5 seconds latency
        mlflow_logger.log_llm_call(
            model_name="phi3:latest",
            prompt="Hello Input",
            response="Hello Output",
            config=config_data,
        )

    # Assertions
    mock_log_param.assert_called_once_with("model_name", "phi3:latest")
    mock_log_params.assert_called_once_with(config_data)
    assert mock_log_text.call_count == 2  # Once for prompt, once for response
    mock_log_metric.assert_called_once_with("latency_seconds", 2.5)


@patch("mlflow.end_run")
def test_end_trace(mock_end_run, mlflow_logger):
    """Test if active traces are terminated and states reset cleanly."""
    mlflow_logger.active_run = MagicMock()
    mlflow_logger.start_time = 12345.6

    mlflow_logger.end_trace()

    assert mlflow_logger.active_run is None
    assert mlflow_logger.start_time is None
    mock_end_run.assert_called_once()
