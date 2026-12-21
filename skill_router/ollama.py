# SPDX-License-Identifier: MIT
"""Optional EmbeddingGemma adapter for an existing local Ollama server."""
import json
from http.client import HTTPConnection


class EmbeddingGemma:
    """Use the local embeddinggemma model. Never pull models or follow redirects."""

    def __init__(self, *, port=11434, timeout=30):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid Ollama port")
        self.port = port
        self.timeout = timeout

    def _request(self, texts):
        payload = json.dumps({"model": "embeddinggemma", "input": texts, "truncate": False})
        connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request("POST", "/api/embed", payload, {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("Local embedding request failed")
            vectors = json.loads(response.read(4 * 1024 * 1024))["embeddings"]
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise ValueError("Unexpected embedding count")
            return vectors
        finally:
            connection.close()

    def embed_documents(self, documents):
        for start in range(0, len(documents), 32):
            texts = [f"title: {name} | text: {description}"
                     for name, description in documents[start:start + 32]]
            yield from self._request(texts)

    def embed_query(self, query):
        return self._request(["task: search result | query: " + query])[0]
