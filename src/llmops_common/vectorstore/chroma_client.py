import os
import logging

os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"

logging.getLogger("posthog").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.posthog").setLevel(logging.CRITICAL)

import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional
from llmops_common.config.settings import settings

class ChromaClient:
    """
    Client wrapper for ChromaDB, optimized for local lightweight vector storage.
    Handles connections to the Dockerized Chroma instance.
    """
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        # Fallback to global settings for server endpoints
        self.host = host or settings.CHROMA_HOST
        self.port = port or settings.CHROMA_PORT
        try:
            self.client = chromadb.HttpClient(
                host=self.host,
                port=self.port,
                settings=ChromaSettings(
                    allow_reset=True,
                    anonymized_telemetry=False
                    )
            )
        except Exception as e:
            print(f"[ChromaClient Error] Could not connect to ChromaDB at {self.host}:{self.port}. {e}")
            raise

    def get_or_create_collection(self, collection_name: str):
        """Retrieves an existing collection or creates a new one."""
        return self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, collection_name: str, documents: List[str], metadatas: Optional[List[Dict[str, Any]]] = None, ids: Optional[List[str]] = None):
        """Adds text documents to a specific collection."""
        collection = self.get_or_create_collection(collection_name)
        if ids is None:
            ids = [f"doc_{i}_{hash(doc)}" for i, doc in enumerate(documents)]
        collection.add(documents=documents, metadatas=metadatas, ids=ids)

    def query_documents(self, collection_name: str, query_texts: List[str], n_results: int = 3) -> Dict[str, Any]:
        """Queries the collection for the most relevant documents based on semantic similarity."""
        collection = self.get_or_create_collection(collection_name)
        return collection.query(query_texts=query_texts, n_results=n_results)
        
    def reset_database(self):
        """Wipes all collections and data."""
        self.client.reset()