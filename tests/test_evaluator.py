from unittest.mock import MagicMock

import pytest

from llmops_common.client.models import TokenUsage
from llmops_common.client.ollama_client import OllamaClient
from llmops_common.eval.evaluator import LLMEvaluator


@pytest.fixture
def mock_ollama_client():
    """Fixture to mock the OllamaClient dependency."""
    return MagicMock(spec=OllamaClient)


@pytest.fixture
def llm_evaluator(mock_ollama_client):
    """Fixture to initialize LLMEvaluator with a mocked client."""
    return LLMEvaluator(client=mock_ollama_client, judge_model="phi3:latest")


def test_parse_score_valid_json(llm_evaluator):
    """Test score extraction from a clean JSON string response."""
    raw_response = '{\n  "reasoning": "Excellent grounding",\n  "score": 0.95\n}'
    score = llm_evaluator._parse_score(raw_response)
    assert score == 0.95


def test_parse_score_fallback_text(llm_evaluator):
    """Test score extraction when the judge outputs text containing a numeric score."""
    raw_response = "The alignment is weak, hence the score is 0.4."
    score = llm_evaluator._parse_score(raw_response)
    assert score == 0.4


def test_evaluate_faithfulness_success(mock_ollama_client, llm_evaluator):
    """Test successful faithfulness evaluation workflow."""
    mock_ollama_client.generate.return_value = '{"reasoning": "Grounded", "score": 1.0}'

    score = llm_evaluator.evaluate_faithfulness(
        context="The model parameters are locked during inference.",
        response="Inference locks the model parameters.",
    )

    assert score == 1.0
    mock_ollama_client.generate.assert_called_once()


def test_evaluate_relevance_success(mock_ollama_client, llm_evaluator):
    """Test successful answer relevance evaluation workflow."""
    mock_ollama_client.generate.return_value = (
        '{"reasoning": "Off-topic completely", "score": 0.1}'
    )

    score = llm_evaluator.evaluate_relevance(
        query="How do I register a model in MLflow?",
        response="ChromaDB uses HNSW indexing underneath.",
    )

    assert score == 0.1
    mock_ollama_client.generate.assert_called_once()


def test_judge_calls_are_counted_apart(mock_ollama_client):
    """Each judge call adds its time and tokens to the judge usage."""
    mock_ollama_client.generate.return_value = '{"score": 1.0}'
    mock_ollama_client.last_usage = TokenUsage(prompt_tokens=120, completion_tokens=8)
    evaluator = LLMEvaluator(client=mock_ollama_client, judge_model="judge:1b")

    evaluator.evaluate_faithfulness(context="c", response="r")
    evaluator.evaluate_relevance(query="q", response="r")
    usage = evaluator.reset_usage()

    assert usage.model == "judge:1b"
    assert usage.calls == 2
    assert len(usage.latencies_s) == 2
    assert (usage.prompt_tokens, usage.completion_tokens) == (240, 16)
    assert evaluator.usage.calls == 0
