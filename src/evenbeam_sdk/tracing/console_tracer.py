import functools
import time
from collections.abc import Callable
from typing import Any


def trace_span(span_name: str):
    """
    Decorator to wrap execution layers into a trace span.
    Provides structural visibility into pipeline workflows.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            print(f"[TRACE START] Entering pipeline execution span: {span_name}")
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                print(f"[TRACE END] Exited span: {span_name} | Latency: {elapsed:.4f}s")
                return result
            except Exception as e:
                elapsed = time.perf_counter() - start
                print(
                    f"[TRACE ERROR] Failed in span: {span_name} | Error: {e} | Execution Time: {elapsed:.4f}s"
                )
                raise

        return wrapper

    return decorator
