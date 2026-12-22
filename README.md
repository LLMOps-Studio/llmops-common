<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-sdk

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**The shared Python package of the Evenbeam labs and studio-core: model clients, release-gate statistics, scorers, the LLM judge and metrics.**

> This README uses ASD-STE100 Simplified Technical English.

## Contents

- [Modules](#modules)
- [Model clients](#model-clients)
- [Release-gate statistics](#release-gate-statistics)
- [LLM judge](#llm-judge)
- [Configuration](#configuration)
- [Tests](#tests)
- [License](#license)

The changes of each release are in [CHANGELOG.md](CHANGELOG.md).

## Modules

| Module | Function |
|---|---|
| `client/` | `BaseLLMClient` with `generate()` and `chat()`. `OllamaClient` (Ollama format) and `OpenAIClient` (OpenAI format: evenbeam-gateway, vLLM, Groq, OpenAI). `get_llm_client()` selects one from `LLM_PROVIDER`. `GatewayAuth` adds the gateway API key to each call. |
| `stats/` | Wilson score interval, McNemar test, Holm correction, Newcombe's paired difference interval, percentiles, and `ReleaseGate`, which gives the verdict of a gate. |
| `eval/` | `AnswerScorer` (`contains`, `exact`, `label_set`, `regex`, `json_field`) and `LLMEvaluator` (LLM judge for faithfulness and relevance). `validate_judge.py` compares the judge with human labels (Cohen's kappa). |
| `vectorstore/` | `ChromaClient`: collections, documents and similarity search. |
| `logging/` | `MLflowLogger`: parameters, metrics and LLM calls of a lab run. |
| `observability/` | `instrument_app()`: HTTP metrics and `/metrics` for a FastAPI app. |
| `tracing/` | `trace_span`: a decorator that prints the start, the end and the time of a function. It is not distributed tracing. |
| `config/` | `Settings`: the service addresses from the environment. |

## Model clients

```python
from evenbeam_sdk.client.factory import get_llm_client

client = get_llm_client()   # LLM_PROVIDER: ollama (default), openai or gateway
answer = client.generate("Name the capital of Turkey.")
```

`OpenAIClient` accepts the Ollama option names that the labs use: `num_predict` becomes `max_tokens`; `temperature`, `top_p`, `seed` and `stop` stay the same. All calls in the platform go through [evenbeam-gateway](https://github.com/evenbeam/evenbeam-gateway) with the key in `LLM_API_KEY`.

`OllamaClient.unload_model()` removes a model from GPU memory (`keep_alive: 0`). Use it between two models on a small GPU.

## Release-gate statistics

`ReleaseGate` makes the checks of a gate and the verdict `PASS`, `FAIL`, `NOT_ENOUGH_DATA` or `ERROR`:

| Check | Method |
|---|---|
| Rate | The lower bound of the Wilson 95% interval must be at least the threshold. |
| Latency | p95 must be at most the limit. |
| Comparison with the baseline | Non-inferiority on the same items: the one-sided lower bound of Newcombe's paired interval for p_candidate − p_baseline must be at least −margin. When the interval is too wide, the result is `NOT_ENOUGH_DATA` with `n_needed`. |

All checks must pass (intersection-union), so the gate needs no multiplicity correction. Holm is for leaderboards that compare many models.

## LLM judge

`LLMEvaluator` asks a judge model for a faithfulness score and a relevance score from 0 to 1. `usage` gives the calls, the time and the tokens of the judge. Before you trust a judge, label a sample by hand and run [docs/judge_validation.md](docs/judge_validation.md) (`scripts/validate_judge_labeling.py`).

## Configuration

| Variable | Default | Function |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai` or `gateway`. |
| `LLM_BASE_URL` | `http://localhost:8080/v1` | OpenAI-format address (the gateway). |
| `LLM_API_KEY` | | Gateway API key. Empty: no `Authorization` header. |
| `OLLAMA_HOST` | `http://localhost:11435` | Ollama-format address. |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | Time limit of one call. |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server. |
| `CHROMA_HOST`, `CHROMA_PORT` | `localhost`, `8000` | ChromaDB. |

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use mocks. They need no Ollama, no ChromaDB, no MLflow and no GPU.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
