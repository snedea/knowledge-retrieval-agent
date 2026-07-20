from __future__ import annotations

import pytest

from app.config import Settings
from app.generate import build_prompt, generate_answer, parse_citation_refs
from app.store import ScoredChunk


def chunk(score: float, kind: str = "doc", text: str = "some text") -> ScoredChunk:
    return ScoredChunk(
        path="proj/README.md",
        project="proj",
        start_line=1,
        end_line=5,
        text=text,
        score=score,
        kind=kind,
        verified_by="Ada" if kind == "fact" else "",
    )


def test_parse_citation_refs_order_unique_bounds() -> None:
    assert parse_citation_refs("A [2] b [1] c [2] d [9]", 3) == [2, 1]
    assert parse_citation_refs("no refs here", 3) == []


async def test_refusal_below_threshold_never_calls_llm(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*args: object, **kwargs: object) -> str:
        raise AssertionError("LLM must not be called on refusal")

    monkeypatch.setattr("app.generate._ollama_chat", boom)
    monkeypatch.setattr("app.generate._claude_chat", boom)

    result = await generate_answer("q", [], settings)
    assert result.refused

    low = [chunk(score=settings.score_threshold - 0.1)]
    result = await generate_answer("q", low, settings)
    assert result.refused
    assert result.citation_refs == []


async def test_inline_grounding_and_context_fallback(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cited(*args: object, **kwargs: object) -> str:
        return "The port is 6333 [1]."

    monkeypatch.setattr("app.generate._ollama_chat", cited)
    chunks = [chunk(score=0.9), chunk(score=0.8)]
    result = await generate_answer("q", chunks, settings)
    assert not result.refused
    assert result.grounding == "inline"
    assert result.citation_refs == [1]

    async def uncited(*args: object, **kwargs: object) -> str:
        return "The port is 6333."

    monkeypatch.setattr("app.generate._ollama_chat", uncited)
    result = await generate_answer("q", chunks, settings)
    assert result.grounding == "context"
    assert result.citation_refs == [1, 2]


async def test_model_not_covered_sentinel_counts_as_refusal(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def off_topic(*args: object, **kwargs: object) -> str:
        return "NOT_COVERED"

    monkeypatch.setattr("app.generate._ollama_chat", off_topic)
    result = await generate_answer("q", [chunk(0.9)], settings)
    assert result.refused


def test_prompt_marks_hallmarked_facts_authoritative() -> None:
    chunks = [chunk(0.95, kind="fact", text="Fact text"), chunk(0.7)]
    prompt = build_prompt("q", chunks)
    assert "[1] HALLMARKED FACT, authoritative (SME-verified by Ada)" in prompt
    assert "[2] unverified corpus doc" in prompt
    # Facts must come before docs in the context.
    assert prompt.index("HALLMARKED FACT") < prompt.index("unverified corpus doc")


def test_claude_backend_requires_key(settings: Settings) -> None:
    updated = settings.model_copy(update={"generation_backend": "claude"})
    import asyncio

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        asyncio.run(generate_answer("q", [chunk(0.9)], updated))
