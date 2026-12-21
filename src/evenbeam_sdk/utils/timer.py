import time
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def timing_context() -> Generator[dict, None, None]:
    """
    Context manager to precisely measure block execution latency.
    Useful for benchmarking feature engineering, embedding generation, and LLM inference.

    Usage:
        with timing_context() as timer:
            # Code to benchmark
        print(timer["elapsed"])
    """
    metrics = {"elapsed": 0.0}
    start_time = time.perf_counter()
    try:
        yield metrics
    finally:
        metrics["elapsed"] = time.perf_counter() - start_time
