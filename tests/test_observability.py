from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from llmops_common.observability.instrumentation import instrument_app


@patch("llmops_common.observability.instrumentation.Instrumentator")
def test_instrument_app_wires_instrument_and_expose(mock_instrumentator_cls):
    """instrument_app() should call .instrument(app).expose(app) and return the instrumentator."""
    mock_instrumentator = MagicMock()
    mock_instrumentator.instrument.return_value = mock_instrumentator
    mock_instrumentator_cls.return_value = mock_instrumentator

    app = FastAPI()
    result = instrument_app(app)

    mock_instrumentator.instrument.assert_called_once_with(app)
    mock_instrumentator.expose.assert_called_once_with(app)
    assert result is mock_instrumentator


def test_instrument_app_exposes_real_metrics_endpoint():
    """End-to-end: a FastAPI app wired with instrument_app() serves real Prometheus metrics at /metrics."""
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    instrument_app(app)
    client = TestClient(app)

    client.get("/ping")
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
