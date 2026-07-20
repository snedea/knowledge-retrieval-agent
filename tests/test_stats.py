from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.hallmark import STATUS_GOLDEN, KnowledgeBase
from app.ingest import Manifest
from app.services import stats_service


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "proj-a").mkdir(parents=True)
    (root / "proj-b").mkdir()
    (root / "README.md").write_text("root doc")
    (root / "proj-a" / "one.md").write_text("a one")
    (root / "proj-a" / "two.md").write_text("a two")
    (root / "proj-b" / "only.md").write_text("b only")
    return root


@pytest.fixture
def settings(tmp_path: Path, corpus: Path) -> Settings:
    return Settings(
        _env_file=None,
        corpus_root=corpus,
        manifest_path=tmp_path / "manifest.db",
        knowledge_db=tmp_path / "knowledge.db",
    )


def seed(settings: Settings) -> None:
    # Distinct sentinel counts everywhere: a swapped field fails loudly.
    manifest = Manifest(settings.resolved_manifest_path)
    manifest.upsert("proj-a/one.md", "h1", 7)
    manifest.upsert("proj-a/two.md", "h2", 11)
    manifest.upsert("README.md", "h3", 3)
    manifest.close()

    kb = KnowledgeBase(settings.resolved_knowledge_db)
    kb.add_fact("golden fact", created_by="Ada", status=STATUS_GOLDEN)
    draft = kb.add_fact("draft fact", created_by="Ada")
    retired = kb.add_fact("dead fact", created_by="Ada", status=STATUS_GOLDEN)
    kb.retire_fact(retired.id)
    assert draft.status == "draft"
    q = kb.queue_question("open question?", routed_to="Ada")
    kb.queue_question("answered question?", routed_to="Ada")
    answered = kb.queue_question("answered question?", routed_to="Ada")
    kb.answer_question(answered.id, "Ada", "yes")
    assert q.status == "open"
    kb.close()


def fake_points(monkeypatch: pytest.MonkeyPatch, counts: dict[str, int | None]) -> None:
    async def _fake(client, collection):  # type: ignore[no-untyped-def]
        return counts[collection]

    monkeypatch.setattr(stats_service, "_point_count", _fake)


async def test_collect_stats_fields(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(settings)
    fake_points(monkeypatch, {"doc_corpus": 21, "doc_corpus_facts": 2})

    stats = await stats_service.collect_stats(settings)

    assert stats.indexed_files == 3
    assert stats.indexed_chunks == 21
    assert stats.last_indexed_at  # ISO timestamp from the manifest
    assert stats.doc_points == 21
    assert stats.fact_points == 2
    assert stats.embed_model == "nomic-embed-text"
    assert stats.generation_model == "llama3.2"
    assert stats.include_only == []

    # Sorted by chunks descending; per-project files vs chunks must not swap.
    assert [(p.project, p.files, p.chunks) for p in stats.projects] == [
        ("proj-a", 2, 18),
        ("(root)", 1, 3),
    ]
    # answer_question mints a golden fact, so golden = 1 seeded + 1 minted.
    assert stats.facts_by_status == {"golden": 2, "draft": 1, "retired": 1}
    assert stats.questions_by_status == {"open": 1, "answered": 1}
    assert stats.coverage is None


async def test_collect_stats_coverage(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(settings)
    fake_points(monkeypatch, {"doc_corpus": 21, "doc_corpus_facts": 2})

    stats = await stats_service.collect_stats(settings, coverage=True, top_n=1)

    cov = stats.coverage
    assert cov is not None
    # 4 eligible files on disk, 3 indexed -> proj-b/only.md is the gap.
    assert cov.eligible_files == 4
    assert cov.unindexed_files == 1
    assert cov.unindexed_projects == 1
    assert [(u.project, u.files) for u in cov.top_unindexed] == [("proj-b", 1)]


async def test_coverage_ignores_include_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # INCLUDE_ONLY narrows indexing, but coverage must measure the WHOLE corpus.
    narrowed = settings.model_copy(update={"include_only": "proj-a"})
    seed(narrowed)
    fake_points(monkeypatch, {"doc_corpus": 21, "doc_corpus_facts": 2})

    stats = await stats_service.collect_stats(narrowed, coverage=True)

    assert stats.include_only == ["proj-a"]
    assert stats.coverage is not None
    assert stats.coverage.eligible_files == 4

    # And the original settings object was not mutated by the coverage walk.
    assert narrowed.include_only == "proj-a"


async def test_absent_collections_are_none_not_zero(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(settings)
    fake_points(monkeypatch, {"doc_corpus": None, "doc_corpus_facts": None})

    stats = await stats_service.collect_stats(settings)
    assert stats.doc_points is None
    assert stats.fact_points is None


async def test_empty_everything(
    tmp_path: Path, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        _env_file=None,
        corpus_root=corpus,
        manifest_path=tmp_path / "fresh-manifest.db",
        knowledge_db=tmp_path / "fresh-knowledge.db",
    )
    fake_points(monkeypatch, {"doc_corpus": 0, "doc_corpus_facts": 0})

    stats = await stats_service.collect_stats(settings)
    assert stats.indexed_files == 0
    assert stats.indexed_chunks == 0
    assert stats.last_indexed_at == ""
    assert stats.projects == []
    assert stats.facts_by_status == {}
    assert stats.questions_by_status == {}
    assert stats.doc_points == 0
