from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.ingest import iter_corpus_files


def make_corpus(root: Path) -> None:
    (root / "projecta" / "docs").mkdir(parents=True)
    (root / "projecta" / "node_modules" / "pkg").mkdir(parents=True)
    (root / "projectb").mkdir()
    (root / ".hidden").mkdir()
    (root / "README.md").write_text("root readme", encoding="utf-8")
    (root / "projecta" / "README.md").write_text("a readme", encoding="utf-8")
    (root / "projecta" / "docs" / "guide.txt").write_text("guide", encoding="utf-8")
    (root / "projecta" / "docs" / "notes.rst").write_text("notes", encoding="utf-8")
    (root / "projecta" / "main.py").write_text("print()", encoding="utf-8")
    (root / "projecta" / "node_modules" / "pkg" / "README.md").write_text(
        "dep readme", encoding="utf-8"
    )
    (root / "projectb" / "CLAUDE.md").write_text("claude", encoding="utf-8")
    (root / "projectb" / "random.txt").write_text("not docs", encoding="utf-8")
    (root / ".hidden" / "secret.md").write_text("hidden", encoding="utf-8")
    (root / "projectb" / "huge.md").write_text("x" * 2048, encoding="utf-8")
    # Office formats count as documentation anywhere in the tree, with their
    # own (larger) size cap.
    (root / "projecta" / "spec.docx").write_bytes(b"x" * 100)
    (root / "projectb" / "manual.pdf").write_bytes(b"x" * 100)
    (root / "projectb" / "big.pptx").write_bytes(b"x" * 3000)


def rel_set(settings: Settings) -> set[str]:
    root = settings.required_corpus_root.resolve()
    return {p.resolve().relative_to(root).as_posix() for p in iter_corpus_files(settings)}


def test_walk_selects_docs_only(tmp_path: Path) -> None:
    make_corpus(tmp_path)
    settings = Settings(
        _env_file=None, corpus_root=tmp_path, max_file_kb=1, office_max_file_kb=2
    )
    selected = rel_set(settings)
    assert selected == {
        "README.md",
        "projecta/README.md",
        "projecta/docs/guide.txt",
        "projecta/docs/notes.rst",
        "projecta/spec.docx",
        "projectb/CLAUDE.md",
        "projectb/manual.pdf",
        # excluded: main.py (code), node_modules, .hidden, random.txt (txt
        # outside docs/), huge.md (over MAX_FILE_KB), big.pptx (over
        # OFFICE_MAX_FILE_KB)
    }


def test_include_only_limits_top_level_dirs_but_keeps_root_files(tmp_path: Path) -> None:
    make_corpus(tmp_path)
    settings = Settings(
        _env_file=None,
        corpus_root=tmp_path,
        include_only="projectb",
        max_file_kb=1,
        office_max_file_kb=2,
    )
    assert rel_set(settings) == {
        "README.md",
        "projectb/CLAUDE.md",
        "projectb/manual.pdf",
    }


def test_extra_exclude_dirs(tmp_path: Path) -> None:
    make_corpus(tmp_path)
    settings = Settings(
        _env_file=None, corpus_root=tmp_path, exclude_dirs="docs", max_file_kb=1
    )
    assert "projecta/docs/guide.txt" not in rel_set(settings)


def test_missing_corpus_root_fails_loudly(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, corpus_root=None)
    try:
        list(iter_corpus_files(settings))
        raised = False
    except RuntimeError as exc:
        raised = True
        assert "CORPUS_ROOT" in str(exc)
    assert raised
