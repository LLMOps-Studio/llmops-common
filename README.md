<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-sdk

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**The shared Python SDK used by every laboratory in the Evenbeam labs ecosystem.**

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-56%20passing-brightgreen)

---

## Recent Updates

- **2026-12** — The release gate compares a candidate with its baseline by a non-inferiority test. `stats/paired.py` gives Newcombe's score interval for the difference of two paired rates. A metric passes when the one-sided lower bound is at least `-margin`. A metric whose interval is too wide gives `NOT_ENOUGH_DATA` and `n_needed`, the approximate number of items that is enough. Metrics combine by intersection-union; Holm stays for leaderboards. `LLMEvaluator.usage` counts the calls, time and tokens of the judge model.
- **2026-12** — Removed `ui/` (`tokens.json`, `inject_theme()`). The labs have no Streamlit apps now: the React UI in `evenbeam-ui` is the only UI and keeps the design tokens.
- **2026-07** — Added `eval/validate_judge.py` — Cohen's kappa between `LLMEvaluator`'s judge scores and real human labels, plus a sample → label → report CLI workflow (`scripts/validate_judge_labeling.py`). See [`docs/judge_validation.md`](docs/judge_validation.md).
- **2026-07** — Added `stats/` — a Wilson score interval, a paired McNemar's test, and a Holm-Bonferroni correction, so proportion metrics and model-vs-model comparisons across labs stop being reported as bare percentages with no interval or significance test.
- **2026-07** — Added `observability/instrumentation.py`'s `instrument_app()` — a one-line Prometheus instrumentation helper every lab calls to expose real `/metrics`, feeding `evenbeam-platform`'s Prometheus/Grafana stack.
- **2026-07** — Added the `BaseLLMClient` abstract interface; `OllamaClient` and `OpenAIClient` now share the same contract, selected at runtime via `get_llm_client()` and the `LLM_PROVIDER` env var.
- **2026-07** — Added `ui/tokens.json` + `inject_theme()` so every lab shares the same color/theme contract.
- **2026-07** — Fixed a `ChromaClient` port inconsistency and pinned a `posthog` version mismatch that was throwing telemetry errors.
- **2026-07** — Renamed `tracer.py` → `console_tracer.py` so it isn't mistaken for a real Langfuse integration.

---

## Why this package exists

If each of the five laboratories (RAG Benchmark, PromptOps, Schema, Review, Memory) re-implemented "how do I call Ollama", "how do I connect to Chroma", "how do I log to MLflow" independently, both code duplication and inconsistency (a 60s timeout in one lab, 300s in another) would be inevitable.

`evenbeam-sdk` centralizes that shared engineering layer **in one place**. When a lab writes:

```python
from evenbeam_sdk.client.factory import get_llm_client
from evenbeam_sdk.logging.mlflow_logger import MLflowLogger
from evenbeam_sdk.eval.evaluator import LLMEvaluator

client = get_llm_client()          # Ollama or OpenAI — decided by env
logger = MLflowLogger("my_experiment")
evaluator = LLMEvaluator(client=client)
```

...it never has to think about which model host to connect to, which timeout to use, how to log to MLflow, or how to score an LLM's output. This package handles the "boring but critical" infrastructure layer of Evenbeam so each lab can focus on its actual problem (RAG optimization, prompt regression, etc.).

---

## Architecture — Module Relationships

```mermaid
flowchart LR
    subgraph Client["client/"]
        Base["BaseLLMClient (abstract interface)"]
        Ollama["OllamaClient"]
        OpenAI["OpenAIClient"]
        Factory["get_llm_client() factory"]
        Factory -->|LLM_PROVIDER=ollama| Ollama
        Factory -->|LLM_PROVIDER=openai| OpenAI
        Ollama -.implements.-> Base
        OpenAI -.implements.-> Base
    end

    subgraph Vectorstore["vectorstore/"]
        Chroma["ChromaClient"]
    end

    subgraph Eval["eval/"]
        Evaluator["LLMEvaluator (LLM-as-judge)"]
    end

    subgraph Logging["logging/"]
        MLflowLogger["MLflowLogger"]
    end

    subgraph Tracing["tracing/"]
        ConsoleTracer["console_tracer (trace_span decorator)"]
    end

    subgraph Observability["observability/"]
        InstrumentApp["instrument_app() (Prometheus /metrics)"]
    end

    subgraph Config["config/"]
        Settings["Settings (pydantic, centralized env management)"]
    end

    Evaluator -->|queries the LLM to score| Factory
    MLflowLogger -.reads.-> Config
    Ollama -.reads.-> Config
    Chroma -.reads.-> Config

    LabApp["Any Lab (api.py)"] --> Client
    LabApp --> Vectorstore
    LabApp --> Eval
    LabApp --> Logging
    LabApp --> Observability

    style Client fill:#1e293b,stroke:#3B82F6,color:#fff
    style Vectorstore fill:#1e293b,stroke:#F97316,color:#fff
    style Eval fill:#1e293b,stroke:#8B5CF6,color:#fff
    style Logging fill:#1e293b,stroke:#10B981,color:#fff
    style Observability fill:#1e293b,stroke:#EAB308,color:#fff
```

---

## Modules — What They Do

### `client/` — LLM client & provider independence

**Problem:** saying "I used Ollama" in a portfolio project is fine, but if a job posting asks for "OpenAI/Anthropic API experience," you shouldn't have to rewrite the whole codebase to demonstrate it.

**Solution — Strategy pattern:** `BaseLLMClient` defines a **contract** for both `generate()` (single-shot prompt→response) and `chat()` (multi-turn conversation). `OllamaClient` implements that contract against the local Ollama API (`/api/generate`, `/api/chat`); `OpenAIClient` implements the same contract against the cloud API (currently scaffolded). The calling layer (a lab's `benchmark.py`, for instance) never knows which implementation is in use:

```python
# in .env: LLM_PROVIDER=ollama  (or openai)
client = get_llm_client()
response = client.generate("What is the capital of Turkey?")
```

This is the backbone of a **"tailor to the job posting"** strategy: if a posting asks for cloud LLM experience, the only change needed is `LLM_PROVIDER=openai` in `.env` plus finishing `OpenAIClient`'s real implementation — no lab's business logic changes.

`OllamaClient` also has a hardware-constraint-specific method: **`unload_model()`**. A 4GB-VRAM GPU can't hold two models in memory at once. When a model test finishes, a `keep_alive: 0` request tells Ollama to evict it from VRAM immediately — without this, back-to-back tests of different models crash with an out-of-memory error.

### `vectorstore/` — why a vector database?

**Concept:** to have an LLM "answer based on this document," you first need to find the **semantically most relevant** chunks of that document. Text is converted into a numeric vector (e.g. a 384-dimensional array) by an **embedding model**; semantically similar text ends up close together in vector space. ChromaDB is a **vector database** that stores these vectors and quickly answers "give me the 3 chunks closest to this query."

`ChromaClient` wraps collection creation (`get_or_create_collection`), document insertion (`add_documents`), and similarity search (`query_documents`).

### `eval/` — LLM-as-a-judge evaluation

**Concept:** how do you measure whether an LLM's free-text output is "good"? In classical ML you'd compare against a ground-truth label and compute accuracy; that doesn't work for free-form text, where two different sentences can carry the same meaning. The **"LLM-as-a-judge"** approach solves this: a separate LLM call is asked to score the generated response against specific criteria.

`LLMEvaluator` computes two core scores:
- **Faithfulness:** how well does the generated response stick to the given context (the retrieved source text)? Or did the model hallucinate information not present in the context?
- **Relevance:** does the generated response actually answer the question asked, or does it drift off-topic?

Both scores are extracted from the judge model's JSON output via `_parse_score` (regex-based) and normalized to 0–1.

**Is the judge itself trustworthy?** `eval/validate_judge.py` computes Cohen's kappa between the judge's scores and real human labels, so "the judge said 0.9" can be backed by an actual agreement statistic instead of trusted on faith. See [`docs/judge_validation.md`](docs/judge_validation.md) for the full sample → label → report workflow (and `scripts/validate_judge_labeling.py` for the CLI that runs it).

### `logging/` — why MLflow?

**Concept:** answering "I tried 5 chunk sizes and 3 models today, which was best?" requires storing the **parameters, metrics, and timestamp** of every trial somewhere. This is known as "experiment tracking" in classical ML — MLflow is the open-source standard for it.

`MLflowLogger` automatically logs every LLM call (`start_trace` → `log_llm_call` → `end_trace`) to MLflow. LangChain's own autologging is deliberately **disabled** (`MLFLOW_AUTOLOGGING_DISABLE=true`) because it caused various type-mismatch errors; a thin, controlled wrapper was chosen instead.

### `tracing/` — the first step toward observability

The `trace_span` decorator in `console_tracer.py` prints when a function starts/finishes and how long it took. This is **not** a real distributed tracing system (like Langfuse) — it's deliberately kept simple, and once Review Lab's real Langfuse integration lands, a sibling `langfuse_tracer.py` module will be added alongside it.

### `observability/` — one-line Prometheus instrumentation

**Problem:** `evenbeam-platform`'s Prometheus/Grafana stack can only show real
data if every lab actually exposes a `/metrics` endpoint — but re-wiring
`prometheus_client`/`prometheus-fastapi-instrumentator` by hand in every lab
means five slightly different implementations instead of one shared
convention.

**Solution:** `instrument_app()` wraps
`prometheus_fastapi_instrumentator.Instrumentator` — one call, added once in
each lab's FastAPI app:

```python
from fastapi import FastAPI
from evenbeam_sdk.observability.instrumentation import instrument_app

app = FastAPI()
instrument_app(app)
```

This gives the app standard HTTP metrics (request count, latency
histogram, in-progress requests) and a real `/metrics` endpoint for free,
scraped by `evenbeam-platform`'s Prometheus over the Docker network. A lab
that wants its own domain-specific metrics (e.g. schema-lab's extraction
success rate) still defines those separately with `prometheus_client`
alongside this — `instrument_app()` only covers the generic HTTP layer.

### `config/` — centralized settings management

`Settings` (a pydantic `BaseModel`) manages every service address (Ollama host, Chroma port, MLflow URI) from one place. It reads from `.env`; no lab hardcodes its own port number.

---

## Test Strategy

Every test (`tests/`) mocks its dependencies with **`unittest.mock`** — no test ever tries to connect to a real Ollama/Chroma/MLflow service. This lets the suite run in seconds on a GPU-less CI runner (GitHub Actions):

```bash
pip install -e ".[dev]"
pytest tests/ -v
# 21 passed
```

---

## Extension Points

| Need | What changes |
|---|---|
| Switch to OpenAI/Anthropic | Finish `client/openai_client.py`, set `LLM_PROVIDER=openai` in `.env` |
| Qdrant/Weaviate/Pinecone | New client under `vectorstore/`, same interface as `ChromaClient` |
| Evaluate with DeepEval/TruLens | `eval/evaluator.py`'s implementation changes; calling code stays the same |
| Real Langfuse tracing | Add `tracing/langfuse_tracer.py` alongside `console_tracer` as an opt-in |

---

## Roadmap

- [ ] Real implementation of `OpenAIClient` (currently scaffolded)
- [ ] `tracing/langfuse_tracer.py` (alongside Review Lab's integration)
- [ ] Complete type annotations and make `mypy` required in CI
- [ ] Publish to PyPI (or GitHub Packages) so other labs can depend on a real `pip install evenbeam-sdk`

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
