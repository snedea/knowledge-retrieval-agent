from __future__ import annotations

from app.embed import OllamaEmbedder
from app.store import ScoredChunk, VectorStore


async def retrieve(
    question: str,
    top_k: int,
    embedder: OllamaEmbedder,
    store: VectorStore,
) -> list[ScoredChunk]:
    vector = (await embedder.embed([question], is_query=True))[0]
    return await store.search(vector, top_k)
