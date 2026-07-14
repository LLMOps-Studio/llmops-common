import pytest
import time
from llmops_common.config.settings import settings
from llmops_common.utils.timer import timing_context
from llmops_common.tracing.console_tracer import trace_span

def test_global_settings_load():
    """Verify that configuration fallbacks deploy properly."""
    assert "http" in settings.OLLAMA_HOST
    assert settings.CHROMA_PORT == 8000
    assert "llmops" in settings.MLFLOW_DEFAULT_EXPERIMENT

def test_timing_context_precision():
    """Ensure the utility timer accurately captures block sleep delays."""
    with timing_context() as timer:
        time.sleep(0.1)
    
    assert timer["elapsed"] >= 0.1

def test_trace_span_decorator():
    """Verify that the execution console_tracer monitors function calls without mutating results."""
    @trace_span("test_span")
    def sample_function(x: int) -> int:
        return x * 2

    output = sample_function(5)
    assert output == 10