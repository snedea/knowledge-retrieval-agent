from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable, Sequence, TypeVar

from qdrant_client import AsyncQdrantClient, models

from app.ingest import Chunk

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768  # nomic-embed-text

# Under heavy host memory pressure (embedding + a large generation model
# resident) Qdrant occasionally drops or times out a request. Observed live
# during a full-corpus index. Same policy as the embedder: retry transients.
RETRIES = 3
RETRY_DELAY_S = 2.0

T = TypeVar("T")


async def _with_retry(op_name: str, fn: Callable[[], Awaitable[T]]) -> T:
    last_exc: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt < RETRIES:
                logger.warning(
                    "qdrant %s failed (attempt %d/%d): %s -- retrying in %.0fs",
                    op_name, attempt, RETRIES, exc, RETRY_DELAY_S * attempt,
                )
                await asyncio.sleep(RETRY_DELAY_S * attempt)
    raise RuntimeError(
        f"Qdrant {op_name} failed after {RETRIES} attempts ({last_exc})."
    ) from last_exc


@dataclass
class ScoredChunk:
    path: str
    project: str
    start_line: int
    end_line: int
    text: str
    score: float
    kind: str = "doc"  # doc | fact
    verified_by: str = ""

    @property
    def source(self) -> str:
        if self.kind == "fact":
            return f"{self.path} (SME-verified by {self.verified_by})"
        return f"{self.path}:{self.start_line}-{self.end_line}"


class VectorStore:
    def __init__(self, url: str, collection: str) -> None:
        self.collection = collection
        self._client = AsyncQdrantClient(url=url)

    async def ping(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception:
            return False

    async def collection_exists(self) -> bool:
        return await self._client.collection_exists(self.collection)

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self.collection):
            return
        await self._client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM, distance=models.Distance.COSINE
            ),
        )
        await self._client.create_payload_index(
            collection_name=self.collection,
            field_name="path",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    async def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunk/vector count mismatch: {len(chunks)} != {len(vectors)}"
            )
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.path}#{c.index}")),
                vector=vectors[i],
                payload={
                    "path": c.path,
                    "project": c.project,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "text": c.text,
                },
            )
            for i, c in enumerate(chunks)
        ]
        await _with_retry(
            "upsert",
            lambda: self._client.upsert(
                collection_name=self.collection, points=points
            ),
        )

    async def delete_by_path(self, path: str) -> None:
        await _with_retry(
            "delete",
            lambda: self._client.delete(
                collection_name=self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="path", match=models.MatchValue(value=path)
                            )
                        ]
                    )
                ),
            ),
        )

    async def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        response = await self._client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        results: list[ScoredChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                ScoredChunk(
                    path=payload.get("path", "?"),
                    project=payload.get("project", "?"),
                    start_line=int(payload.get("start_line", 0)),
                    end_line=int(payload.get("end_line", 0)),
                    text=payload.get("text", ""),
                    score=float(point.score),
                )
            )
        return results

    async def aclose(self) -> None:
        await self._client.close()
