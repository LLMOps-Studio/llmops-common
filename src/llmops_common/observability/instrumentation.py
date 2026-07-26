from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator


def instrument_app(app: FastAPI) -> Instrumentator:
    """
    Attach standard HTTP metrics (request count, latency, in-progress
    requests) to a FastAPI app and expose them at /metrics.

    Usage:
        from llmops_common.observability.instrumentation import instrument_app

        app = FastAPI()
        instrument_app(app)
    """
    instrumentator = Instrumentator()
    instrumentator.instrument(app).expose(app)
    return instrumentator
