from __future__ import annotations

from typing import Sequence

import httpx

# nomic-embed-text is trained with task prefixes; using them measurably
# improves retrieval quality.
QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "

BATCH_SIZE = 32


class OllamaEmbedder:
    def __init__(self, host: str, model: str) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self._client = httpx.AsyncClient(base_url=self.host, timeout=120.0)

    async def ping(self) -> bool:
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    async def check_model(self) -> None:
        """Fail loudly with the exact remediation if Ollama or the embedding
        model is unavailable."""
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama is not reachable at {self.host} ({exc}). "
                "Start it on the host with: ollama serve"
            ) from exc
        names = {m["name"] for m in response.json().get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise RuntimeError(
                f"Embedding model '{self.model}' is not pulled in Ollama. "
                f"Run: ollama pull {self.model}"
            )

    async def embed(
        self, texts: Sequence[str], *, is_query: bool = False
    ) -> list[list[float]]:
        prefix = QUERY_PREFIX if is_query else DOCUMENT_PREFIX
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = [prefix + t for t in texts[start : start + BATCH_SIZE]]
            try:
                response = await self._client.post(
                    "/api/embed", json={"model": self.model, "input": batch}
                )
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"Ollama is not reachable at {self.host} ({exc}). "
                    "Start it on the host with: ollama serve"
                ) from exc
            if response.status_code == 404:
                raise RuntimeError(
                    f"Embedding model '{self.model}' is not pulled in Ollama. "
                    f"Run: ollama pull {self.model}"
                )
            response.raise_for_status()
            payload = response.json()
            embeddings = payload.get("embeddings")
            if not embeddings or len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama /api/embed returned {len(embeddings or [])} vectors "
                    f"for {len(batch)} inputs (model {self.model})."
                )
            vectors.extend(embeddings)
        return vectors

    async def aclose(self) -> None:
        await self._client.aclose()
