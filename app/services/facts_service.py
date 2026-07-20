from __future__ import annotations

from app.config import Settings
from app.hallmark import (
    STATUS_GOLDEN,
    Fact,
    KnowledgeBase,
    QueuedQuestion,
    validate_sme,
)
from app.services.query_service import make_embedder, make_fact_index


async def _sync_golden(fact: Fact, settings: Settings) -> None:
    """Embed a golden fact into the fact index. Fails loudly if Ollama or
    Qdrant are down, so a hallmark never silently stays unsearchable."""
    embedder = make_embedder(settings)
    index = make_fact_index(settings)
    try:
        await embedder.check_model()
        vector = (await embedder.embed([fact.statement]))[0]
        await index.upsert_fact(fact, vector)
    finally:
        await embedder.aclose()
        await index.aclose()


async def add_fact(
    statement: str,
    sme: str,
    settings: Settings,
    topics: str = "",
    source: str = "",
    golden: bool = False,
) -> Fact:
    """Add a fact. Drafts stay invisible to the agent; --golden hallmarks
    immediately (SME must be registered when a registry is configured)."""
    if golden:
        validate_sme(sme, settings.sme_registry)
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        fact = kb.add_fact(
            statement,
            created_by=sme,
            topics=topics,
            source=source,
            status=STATUS_GOLDEN if golden else "draft",
        )
    finally:
        kb.close()
    if fact.status == STATUS_GOLDEN:
        await _sync_golden(fact, settings)
    return fact


async def hallmark_fact(fact_id: int, sme: str, settings: Settings) -> Fact:
    validate_sme(sme, settings.sme_registry)
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        fact = kb.hallmark_fact(fact_id, sme)
    finally:
        kb.close()
    await _sync_golden(fact, settings)
    return fact


async def retire_fact(fact_id: int, settings: Settings) -> Fact:
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        fact = kb.retire_fact(fact_id)
    finally:
        kb.close()
    index = make_fact_index(settings)
    try:
        await index.delete_fact(fact_id)
    finally:
        await index.aclose()
    return fact


def list_facts(settings: Settings, status: str | None = None) -> list[Fact]:
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        return kb.list_facts(status)
    finally:
        kb.close()


def list_questions(
    settings: Settings, status: str | None = None
) -> list[QueuedQuestion]:
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        return kb.list_questions(status)
    finally:
        kb.close()


async def answer_question(
    question_id: int, sme: str, answer: str, settings: Settings
) -> tuple[Fact, list[Fact]]:
    """SME answers an assay-queue question: the answer becomes a golden fact
    (their name is on it) and the agent answers it automatically from now on.

    Re-answering supersedes: earlier golden facts minted from the same
    question are auto-retired, otherwise the stale fact can outrank the
    new one in retrieval. Returns (new_fact, retired_facts)."""
    validate_sme(sme, settings.sme_registry)
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        source = f"assay-queue#{question_id}"
        superseded = [f for f in kb.list_facts(STATUS_GOLDEN) if f.source == source]
        fact = kb.answer_question(question_id, sme, answer)
        retired = [kb.retire_fact(f.id) for f in superseded]
    finally:
        kb.close()
    await _sync_golden(fact, settings)
    if retired:
        index = make_fact_index(settings)
        try:
            for old in retired:
                await index.delete_fact(old.id)
        finally:
            await index.aclose()
    return fact, retired
