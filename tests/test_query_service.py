from __future__ import annotations

import pytest

from app.config import Settings
from app.services import query_service
from app.store import ScoredChunk


class FakeEmbedder:
    async def embed(self, texts, *, is_query: bool = False):  # type: ignore[no-untyped-def]
        return [[0.0] * 768 for _ in texts]

    async def aclose(self) -> None:
        pass


class FakeStore:
    def __init__(self, results: list[ScoredChunk]) -> None:
        self.results = results

    async def search(self, vector, top_k):  # type: ignore[no-untyped-def]
        return self.results[:top_k]

    async def aclose(self) -> None:
        pass


class FakeFactIndex:
    def __init__(self, results: list[ScoredChunk]) -> None:
        self.results = results

    async def search(self, vector, top_k):  # type: ignore[no-untyped-def]
        return self.results[:top_k]

    async def aclose(self) -> None:
        pass


def doc(score: float) -> ScoredChunk:
    return ScoredChunk("p/a.md", "p", 1, 2, "doc text", score)


def fact(score: float) -> ScoredChunk:
    return ScoredChunk(
        "hallmark-fact#1", "(hallmarked)", 0, 0, "fact text", score,
        kind="fact", verified_by="Ada",
    )


def wire(
    monkeypatch: pytest.MonkeyPatch,
    facts: list[ScoredChunk],
    docs: list[ScoredChunk],
) -> None:
    monkeypatch.setattr(query_service, "make_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(query_service, "make_store", lambda s: FakeStore(docs))
    monkeypatch.setattr(query_service, "make_fact_index", lambda s: FakeFactIndex(facts))


async def test_refusal_escalates_to_routed_sme(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire(monkeypatch, facts=[], docs=[doc(0.10)])
    routed = settings.model_copy(update={"smes": "Ada:infra,Sam:household"})

    result = await query_service.run_query("something about the infra", routed)
    assert result.refused
    assert result.routed_to == "Ada"
    assert result.question_id is not None
    assert "I don't know" in result.answer
    assert "Ada" in result.answer

    # The question landed in the assay queue exactly once, even when re-asked.
    again = await query_service.run_query("something about the infra", routed)
    assert again.question_id == result.question_id


async def test_golden_fact_bypasses_refusal_and_outranks_docs(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0.70: above the refusal threshold, below the direct-answer threshold,
    # so the LLM synthesizes with the fact leading the context.
    wire(monkeypatch, facts=[fact(0.70)], docs=[doc(0.10)])

    async def llm(prompt: str, s: Settings) -> str:
        assert "HALLMARKED FACT" in prompt
        return "Answer from fact [1]."

    monkeypatch.setattr("app.generate._ollama_chat", llm)
    result = await query_service.run_query("q", settings)
    assert not result.refused
    assert result.grounding == "golden"
    assert result.citations[0].source.startswith("hallmark-fact#1")
    assert "Ada" in result.citations[0].source
    # Fact is first in the combined context, docs after.
    assert result.retrieved[0].kind == "fact"


async def test_strong_fact_match_returns_sme_answer_verbatim(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    strong = fact(0.92)
    strong.text = "Q: Where is the coffee maker?\nA: Next to the sink."
    wire(monkeypatch, facts=[strong], docs=[doc(0.10)])

    async def boom(*args: object, **kwargs: object) -> str:
        raise AssertionError("LLM must not run for a strong hallmarked match")

    monkeypatch.setattr("app.generate._ollama_chat", boom)
    result = await query_service.run_query("q", settings)
    assert not result.refused
    assert result.grounding == "golden"
    assert result.answer == "Next to the sink."
    assert result.citations[0].source == "hallmark-fact#1 (SME-verified by Ada)"


async def test_llm_refusal_falls_back_to_golden_fact_verbatim(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 0.65-0.80 gap: fact passes the support gate but not the verbatim
    # gate, and the generation model balks at using it. SME-verified
    # knowledge must come back verbatim, never be discarded or re-queued.
    mid = fact(0.70)
    mid.text = "Q: What is my mother's maiden name?\nA: Smith."
    wire(monkeypatch, facts=[mid], docs=[doc(0.10)])

    async def refuses(prompt: str, s: Settings) -> str:
        return "NOT_COVERED"

    monkeypatch.setattr("app.generate._ollama_chat", refuses)
    result = await query_service.run_query("q", settings)
    assert not result.refused
    assert result.grounding == "golden"
    assert result.answer == "Smith."
    assert result.citations[0].source == "hallmark-fact#1 (SME-verified by Ada)"
    assert result.question_id is None

    # Nothing was escalated: the assay queue stayed empty.
    from app.hallmark import KnowledgeBase

    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        assert kb.list_questions() == []
    finally:
        kb.close()


async def test_llm_refusal_without_facts_still_escalates(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire(monkeypatch, facts=[], docs=[doc(0.90)])

    async def refuses(prompt: str, s: Settings) -> str:
        return "NOT_COVERED"

    monkeypatch.setattr("app.generate._ollama_chat", refuses)
    result = await query_service.run_query("q", settings)
    assert result.refused
    assert result.grounding == "none"
    assert result.question_id is not None


async def test_weak_facts_are_filtered_out(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire(monkeypatch, facts=[fact(0.10)], docs=[doc(0.90)])

    async def llm(prompt: str, s: Settings) -> str:
        assert "HALLMARKED FACT" not in prompt
        return "Answer from docs [1]."

    monkeypatch.setattr("app.generate._ollama_chat", llm)
    result = await query_service.run_query("q", settings)
    assert not result.refused
    assert result.grounding == "inline"
    # The weak fact was dropped from the context entirely.
    assert all(r.kind == "doc" for r in result.retrieved)
    assert result.citations[0].path == "p/a.md"
