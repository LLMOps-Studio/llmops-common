from unittest.mock import MagicMock, patch

import pytest

from llmops_common.vectorstore.chroma_client import ChromaClient


@pytest.fixture
def mock_chroma_client():
    """Fixture to initialize ChromaClient with mocked internal HTTP client."""
    with patch("chromadb.HttpClient") as mock_http_client:
        client = ChromaClient(host="localhost", port=8000)
        client.client = mock_http_client.return_value
        return client


def test_chroma_initialization(mock_chroma_client):
    """Test if the client initializes with correct host and port."""
    assert mock_chroma_client.host == "localhost"
    assert mock_chroma_client.port == 8000


def test_get_or_create_collection(mock_chroma_client):
    """Test collection retrieval/creation."""
    mock_collection = MagicMock()
    mock_chroma_client.client.get_or_create_collection.return_value = mock_collection

    collection = mock_chroma_client.get_or_create_collection("test_collection")

    assert collection == mock_collection
    mock_chroma_client.client.get_or_create_collection.assert_called_once_with(
        name="test_collection"
    )


def test_add_documents(mock_chroma_client):
    """Test adding documents to a collection with auto-generated IDs."""
    mock_collection = MagicMock()
    mock_chroma_client.client.get_or_create_collection.return_value = mock_collection

    docs = ["AI Systems Engineering", "Vector databases are fast"]
    mock_chroma_client.add_documents("test_collection", documents=docs)

    mock_collection.add.assert_called_once()
    kwargs = mock_collection.add.call_args.kwargs
    assert kwargs["documents"] == docs
    assert len(kwargs["ids"]) == 2
    assert "doc_0_" in kwargs["ids"][0]


def test_query_documents(mock_chroma_client):
    """Test querying the collection for relevant documents."""
    mock_collection = MagicMock()
    mock_collection.query.return_value = {"documents": [["Vector databases are fast"]]}
    mock_chroma_client.client.get_or_create_collection.return_value = mock_collection

    result = mock_chroma_client.query_documents(
        "test_collection", query_texts=["fast DBs"], n_results=1
    )

    assert result["documents"][0][0] == "Vector databases are fast"
    mock_collection.query.assert_called_once_with(query_texts=["fast DBs"], n_results=1)
