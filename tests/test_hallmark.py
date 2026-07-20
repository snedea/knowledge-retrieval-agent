from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.hallmark import (
    STATUS_DRAFT,
    STATUS_GOLDEN,
    STATUS_RETIRED,
    KnowledgeBase,
    route_sme,
    validate_sme,
)


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    return KnowledgeBase(tmp_path / "knowledge.db")


def test_fact_lifecycle(kb: KnowledgeBase) -> None:
    fact = kb.add_fact("Qdrant runs on port 6333", created_by="Ada")
    assert fact.status == STATUS_DRAFT
    assert fact.verified_by == ""

    golden = kb.hallmark_fact(fact.id, "Ada")
    assert golden.status == STATUS_GOLDEN
    assert golden.verified_by == "Ada"
    assert golden.verified_at

    retired = kb.retire_fact(fact.id)
    assert retired.status == STATUS_RETIRED

    assert kb.list_facts(STATUS_GOLDEN) == []
    assert [f.id for f in kb.list_facts(STATUS_RETIRED)] == [fact.id]


def test_add_golden_directly_stamps_creator(kb: KnowledgeBase) -> None:
    fact = kb.add_fact("Grafana is on 3000", created_by="Ada", status=STATUS_GOLDEN)
    assert fact.verified_by == "Ada"
    assert fact.verified_at


def test_assay_queue_idempotent_and_answerable(kb: KnowledgeBase) -> None:
    q1 = kb.queue_question("What is the NFS host?", routed_to="Ada")
    q2 = kb.queue_question("What is the NFS host?", routed_to="Ada")
    assert q1.id == q2.id
    assert q1.status == "open"

    fact = kb.answer_question(q1.id, "Ada", "The storage server, over NFS.")
    assert fact.status == STATUS_GOLDEN
    assert fact.verified_by == "Ada"
    assert "What is the NFS host?" in fact.statement
    assert "The storage server, over NFS." in fact.statement
    assert fact.source == f"assay-queue#{q1.id}"

    answered = kb.get_question(q1.id)
    assert answered is not None
    assert answered.status == "answered"
    assert answered.answered_by == "Ada"


def test_requeue_after_fact_retired_reopens_question(kb: KnowledgeBase) -> None:
    q1 = kb.queue_question("What is the NAS cadence?", routed_to="Ada")
    fact = kb.answer_question(q1.id, "Ada", "Every 45 minutes.")
    kb.retire_fact(fact.id)

    # The agent can no longer answer, so escalation queues the question again:
    # the answered row must reopen instead of staying invisible to the SME.
    q2 = kb.queue_question("What is the NAS cadence?", routed_to="Sam")
    assert q2.id == q1.id
    assert q2.status == "open"
    assert q2.routed_to == "Sam"
    assert [q.id for q in kb.list_questions("open")] == [q1.id]


class RecordingFactIndex:
    def __init__(self) -> None:
        self.deleted: list[int] = []

    async def delete_fact(self, fact_id: int) -> None:
        self.deleted.append(fact_id)

    async def aclose(self) -> None:
        pass


async def test_answer_question_auto_retires_superseded_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services import facts_service

    settings = Settings(_env_file=None, knowledge_db=tmp_path / "knowledge.db")
    index = RecordingFactIndex()

    async def no_sync(fact, settings):  # type: ignore[no-untyped-def]
        pass

    monkeypatch.setattr(facts_service, "_sync_golden", no_sync)
    monkeypatch.setattr(facts_service, "make_fact_index", lambda s: index)

    kb = KnowledgeBase(settings.resolved_knowledge_db)
    q = kb.queue_question("What coffee maker is in the kitchen?", routed_to="Ada")
    # An unrelated golden fact must survive the supersede pass untouched.
    other = kb.add_fact("Grafana is on 3000", created_by="Ada", status=STATUS_GOLDEN)
    kb.close()

    first, retired = await facts_service.answer_question(
        q.id, "Ada", "A Breville.", settings
    )
    assert retired == []

    second, retired = await facts_service.answer_question(
        q.id, "Ada", "A Wolf Gourmet WGCM100S.", settings
    )
    assert [f.id for f in retired] == [first.id]
    assert all(f.status == STATUS_RETIRED for f in retired)
    assert index.deleted == [first.id]

    kb = KnowledgeBase(settings.resolved_knowledge_db)
    golden_ids = [f.id for f in kb.list_facts(STATUS_GOLDEN)]
    kb.close()
    assert second.id in golden_ids
    assert other.id in golden_ids
    assert first.id not in golden_ids


def test_route_sme_by_domain_then_fallback() -> None:
    registry = {"Ada": ["infra", "docker"], "Sam": ["household"]}
    assert route_sme("Which docker container serves n8n?", registry) == "Ada"
    assert route_sme("Where do we keep the household budget?", registry) == "Sam"
    assert route_sme("Something entirely else", registry) == "Ada"
    assert route_sme("anything", {}) == ""


def test_validate_sme_enforces_registry() -> None:
    registry = {"Ada": ["infra"]}
    validate_sme("Ada", registry)
    validate_sme("anyone", {})  # empty registry allows anyone
    with pytest.raises(ValueError, match="not a registered SME"):
        validate_sme("Rando", registry)


def test_sme_registry_parsing() -> None:
    settings = Settings(
        _env_file=None, smes="Ada:infra|infrastructure, Sam:household"
    )
    assert settings.sme_registry == {
        "Ada": ["infra", "infrastructure"],
        "Sam": ["household"],
    }
    assert Settings(_env_file=None, smes="").sme_registry == {}
