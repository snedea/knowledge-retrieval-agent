from __future__ import annotations

import httpx
import pytest

from app import embed as embed_mod
from app.embed import OllamaEmbedder


class FakeResponse:
    def __init__(self, status_code: int, embeddings: list[list[float]] | None = None):
        self.status_code = status_code
        self._embeddings = embeddings
        self.text = "boom"
        self.request = httpx.Request("POST", "http://x/api/embed")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=self.request, response=None)  # type: ignore[arg-type]

    def json(self) -> dict:
        return {"embeddings": self._embeddings}


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embed_mod, "RETRY_DELAY_S", 0.0)


async def test_transient_400_is_retried_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Observed live: Ollama 400s under memory pressure, then recovers.
    e = OllamaEmbedder("http://localhost:11434", "nomic-embed-text")
    responses = [FakeResponse(400), FakeResponse(200, [[0.1] * 768])]

    async def fake_post(url, json):  # type: ignore[no-untyped-def]
        return responses.pop(0)

    monkeypatch.setattr(e._client, "post", fake_post)
    vectors = await e.embed(["hello"])
    assert len(vectors) == 1
    assert responses == []  # both responses consumed: one failure, one retry
    await e.aclose()


async def test_persistent_failure_raises_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = OllamaEmbedder("http://localhost:11434", "nomic-embed-text")
    calls = 0

    async def always_400(url, json):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return FakeResponse(400)

    monkeypatch.setattr(e._client, "post", always_400)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        await e.embed(["hello"])
    assert calls == embed_mod.RETRIES
    await e.aclose()


async def test_404_model_missing_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    e = OllamaEmbedder("http://localhost:11434", "nomic-embed-text")
    calls = 0

    async def missing(url, json):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return FakeResponse(404)

    monkeypatch.setattr(e._client, "post", missing)
    with pytest.raises(RuntimeError, match="not pulled"):
        await e.embed(["hello"])
    assert calls == 1  # retrying a missing model is pointless
    await e.aclose()
