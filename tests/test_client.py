from unittest.mock import MagicMock, patch

import pytest

from llmops_common.client.ollama_client import OllamaClient


@pytest.fixture
def ollama_client():
    """Fixture to initialize OllamaClient with a test host."""
    return OllamaClient(host="http://localhost:11435", default_model="phi3:latest")


def test_client_initialization(ollama_client):
    """Test if the client initializes with correct endpoints and defaults."""
    assert ollama_client.host == "http://localhost:11435"
    assert ollama_client.default_model == "phi3:latest"
    assert "api/generate" in ollama_client.generate_endpoint
    assert "api/chat" in ollama_client.chat_endpoint
    assert ollama_client.default_options["num_ctx"] == 2048


@patch("requests.post")
def test_generate_success(mock_post, ollama_client):
    """Test successful response generation from Ollama API."""
    # Mocking the HTTP response from requests.post
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "This is a successful AI response."}
    mock_post.return_value = mock_response

    response = ollama_client.generate("Test prompt")

    assert response == "This is a successful AI response."
    mock_post.assert_called_once()


@patch("requests.post")
def test_generate_model_not_found_404(mock_post, ollama_client):
    """Test if the client raises a RuntimeError when the model is not found (404)."""
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = '{"error": "model not found"}'
    mock_response.json.return_value = {"error": "model not found"}
    mock_post.return_value = mock_response

    with pytest.raises(RuntimeError) as exc_info:
        ollama_client.generate("Test prompt", model="non-existent-model")

    assert "not found" in str(exc_info.value)


@patch("requests.post")
def test_chat_success(mock_post, ollama_client):
    """Test successful multi-turn chat interaction."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "message": {"role": "assistant", "content": "Hello user!"}
    }
    mock_post.return_value = mock_response

    messages = [{"role": "user", "content": "Hello"}]
    response = ollama_client.chat(messages)

    assert response == "Hello user!"
    mock_post.assert_called_once()


# ---------------------------------------------------------------- gateway / OpenAI


def test_ollama_client_sends_gateway_key(monkeypatch):
    from llmops_common.config.settings import settings

    monkeypatch.setattr(settings, "LLM_API_KEY", "llk_test")
    client = OllamaClient(host="http://gw:8080")
    with patch("requests.post") as post:
        post.return_value = MagicMock(status_code=200, json=lambda: {"response": "ok"})
        client.generate("hi", model="phi3:mini")
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer llk_test"}


def test_openai_client_maps_options_and_usage():
    from llmops_common.client.openai_client import OpenAIClient

    client = OpenAIClient(base_url="http://gw:8080/v1", api_key="llk_x")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "choices": [{"message": {"content": "answer"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }
    with patch("requests.post", return_value=resp) as post:
        out = client.generate(
            "q",
            model="mock",
            options={"num_predict": 64, "num_ctx": 4096, "temperature": 0},
        )
    assert out == "answer"
    body = post.call_args.kwargs["json"]
    assert body["max_tokens"] == 64 and body["temperature"] == 0
    assert "num_ctx" not in body
    assert body["messages"] == [{"role": "user", "content": "q"}]
    assert post.call_args.args[0] == "http://gw:8080/v1/chat/completions"
    assert client.last_usage["prompt_tokens"] == 3


def test_openai_client_429_is_clear():
    from llmops_common.client.openai_client import OpenAIClient

    client = OpenAIClient(base_url="http://gw/v1", api_key="")
    resp = MagicMock(status_code=429, text="slow")
    with (
        patch("requests.post", return_value=resp),
        pytest.raises(RuntimeError, match="limit"),
    ):
        client.chat([{"role": "user", "content": "x"}])


def test_factory_gateway(monkeypatch):
    from llmops_common.client.factory import get_llm_client
    from llmops_common.client.openai_client import OpenAIClient

    monkeypatch.setenv("LLM_PROVIDER", "gateway")
    assert isinstance(get_llm_client(), OpenAIClient)


def test_langchain_kwargs(monkeypatch):
    from llmops_common.client.auth import GatewayAuth
    from llmops_common.config.settings import settings

    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    assert GatewayAuth.langchain_ollama_kwargs() == {}
    monkeypatch.setattr(settings, "LLM_API_KEY", "k")
    assert GatewayAuth.langchain_ollama_kwargs() == {
        "client_kwargs": {"headers": {"Authorization": "Bearer k"}}
    }
