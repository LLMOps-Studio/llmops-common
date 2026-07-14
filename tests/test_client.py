import pytest
from unittest.mock import patch, MagicMock
import requests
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
    mock_response.json.return_value = {"message": {"role": "assistant", "content": "Hello user!"}}
    mock_post.return_value = mock_response

    messages = [{"role": "user", "content": "Hello"}]
    response = ollama_client.chat(messages)
    
    assert response == "Hello user!"
    mock_post.assert_called_once()