from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.ingest import Manifest, file_hash, plan_ingest


def make_settings(tmp_path: Path) -> Settings:
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    return Settings(_env_file=None, corpus_root=corpus)


def test_new_files_are_indexed_then_skipped(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    doc = settings.required_corpus_root / "README.md"
    doc.write_text("# Hello\n", encoding="utf-8")
    manifest = Manifest(tmp_path / "manifest.db")

    plan = plan_ingest(settings, manifest)
    assert [p.name for p in plan.to_index] == ["README.md"]
    assert plan.skipped == 0

    manifest.upsert("README.md", file_hash(doc), 1)
    plan = plan_ingest(settings, manifest)
    assert plan.to_index == []
    assert plan.skipped == 1
    manifest.close()


def test_changed_file_reindexed(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    doc = settings.required_corpus_root / "README.md"
    doc.write_text("v1", encoding="utf-8")
    manifest = Manifest(tmp_path / "manifest.db")
    manifest.upsert("README.md", file_hash(doc), 1)

    doc.write_text("v2", encoding="utf-8")
    plan = plan_ingest(settings, manifest)
    assert [p.name for p in plan.to_index] == ["README.md"]
    assert plan.skipped == 0
    manifest.close()


def test_deleted_file_purged(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    manifest = Manifest(tmp_path / "manifest.db")
    manifest.upsert("gone/OLD.md", "deadbeef", 3)

    plan = plan_ingest(settings, manifest)
    assert plan.to_purge == ["gone/OLD.md"]
    manifest.delete("gone/OLD.md")
    assert manifest.all_paths() == set()
    manifest.close()


def test_full_reindex_ignores_manifest(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    doc = settings.required_corpus_root / "README.md"
    doc.write_text("# Hello\n", encoding="utf-8")
    manifest = Manifest(tmp_path / "manifest.db")
    manifest.upsert("README.md", file_hash(doc), 1)

    plan = plan_ingest(settings, manifest, full=True)
    assert [p.name for p in plan.to_index] == ["README.md"]
    manifest.close()
