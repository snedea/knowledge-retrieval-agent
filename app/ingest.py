from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.config import Settings

DOC_SUFFIXES_ANYWHERE = {".md"}
DOC_SUFFIXES_IN_DOCS_DIR = {".md", ".txt", ".rst"}
# Office formats are documentation wherever they live in the corpus. They are
# converted to markdown text before chunking; legacy binary .doc/.ppt are
# attempted best-effort and skipped with a warning if conversion fails.
OFFICE_SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx", ".doc", ".ppt"}
HEADING_RE = re.compile(r"^#{1,6}\s")

_markitdown = None


def _convert_office(path: Path) -> str:
    """Convert an office document to markdown text via MarkItDown."""
    global _markitdown
    if _markitdown is None:
        try:
            from markitdown import MarkItDown
        except ImportError as exc:
            raise RuntimeError(
                "markitdown is required for PDF/Office ingestion. "
                "Run: pip install 'markitdown[docx,pdf,pptx,xlsx]'"
            ) from exc
        _markitdown = MarkItDown(enable_plugins=False)
    return _markitdown.convert(str(path)).text_content


def load_text(path: Path) -> str:
    """Read a corpus file as text, converting office formats to markdown.
    Line numbers for converted formats refer to the extracted text."""
    if path.suffix.lower() in OFFICE_SUFFIXES:
        return _convert_office(path)
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass
class Chunk:
    path: str  # relative to corpus root, POSIX style
    project: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    index: int  # position of this chunk within its file


def _is_doc_file(path: Path, root: Path) -> bool:
    name = path.name
    suffix = path.suffix.lower()
    if name.startswith("README"):
        return True
    if suffix in DOC_SUFFIXES_ANYWHERE or suffix in OFFICE_SUFFIXES:
        return True
    rel_parts = path.relative_to(root).parts[:-1]
    if "docs" in rel_parts and suffix in DOC_SUFFIXES_IN_DOCS_DIR:
        return True
    return False


def iter_corpus_files(settings: Settings) -> Iterator[Path]:
    """Yield documentation files under CORPUS_ROOT, honoring the exclusion
    rules and the optional INCLUDE_ONLY top-level allowlist."""
    root = settings.required_corpus_root.resolve()
    if not root.is_dir():
        raise RuntimeError(f"CORPUS_ROOT does not exist or is not a directory: {root}")
    include_only = set(settings.include_only_list)
    excluded = settings.excluded_dir_names
    max_bytes = settings.max_file_kb * 1024
    max_office_bytes = settings.office_max_file_kb * 1024

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d not in excluded
            and not (
                include_only and current == root and d not in include_only
            )
        )
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            path = current / filename
            if path.is_symlink():
                continue
            if not _is_doc_file(path, root):
                continue
            cap = (
                max_office_bytes
                if path.suffix.lower() in OFFICE_SUFFIXES
                else max_bytes
            )
            try:
                if path.stat().st_size > cap:
                    continue
            except OSError:
                continue
            yield path


def _project_of(rel_path: Path) -> str:
    return rel_path.parts[0] if len(rel_path.parts) > 1 else "(root)"


@dataclass
class _Paragraph:
    start_line: int
    end_line: int
    text: str


def _paragraphs(lines: list[str], first_line_no: int) -> list[_Paragraph]:
    paragraphs: list[_Paragraph] = []
    buf: list[str] = []
    buf_start = first_line_no
    for offset, line in enumerate(lines):
        line_no = first_line_no + offset
        if line.strip():
            if not buf:
                buf_start = line_no
            buf.append(line)
        elif buf:
            paragraphs.append(_Paragraph(buf_start, line_no - 1, "\n".join(buf)))
            buf = []
    if buf:
        paragraphs.append(
            _Paragraph(buf_start, first_line_no + len(lines) - 1, "\n".join(buf))
        )
    return paragraphs


def _split_long_paragraph(paragraph: _Paragraph, max_chars: int) -> list[_Paragraph]:
    lines = paragraph.text.split("\n")
    pieces: list[_Paragraph] = []
    buf: list[str] = []
    size = 0
    start = paragraph.start_line
    for offset, line in enumerate(lines):
        line_no = paragraph.start_line + offset
        if buf and size + len(line) + 1 > max_chars:
            pieces.append(_Paragraph(start, line_no - 1, "\n".join(buf)))
            buf = []
            size = 0
            start = line_no
        buf.append(line)
        size += len(line) + 1
    if buf:
        pieces.append(_Paragraph(start, paragraph.end_line, "\n".join(buf)))
    return pieces


def _sections(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Split file lines into (first_line_no, lines) sections at markdown
    headings. Content before the first heading is its own section."""
    sections: list[tuple[int, list[str]]] = []
    current: list[str] = []
    current_start = 1
    for offset, line in enumerate(lines):
        line_no = offset + 1
        if HEADING_RE.match(line) and current:
            sections.append((current_start, current))
            current = []
            current_start = line_no
        current.append(line)
    if current:
        sections.append((current_start, current))
    return sections


def chunk_file(
    path: Path,
    root: Path,
    max_chars: int = 1600,
    overlap_chars: int = 200,
) -> list[Chunk]:
    """Chunk a doc file on headings, then pack paragraphs up to max_chars.
    Consecutive chunks within a section overlap by the previous chunk's last
    paragraph when it is short enough. Line ranges are 1-based inclusive and
    always describe real file lines."""
    text = load_text(path)
    lines = text.split("\n")
    rel = path.resolve().relative_to(root.resolve())
    rel_posix = rel.as_posix()
    project = _project_of(rel)

    chunks: list[Chunk] = []
    for section_start, section_lines in _sections(lines):
        paragraphs: list[_Paragraph] = []
        for paragraph in _paragraphs(section_lines, section_start):
            if len(paragraph.text) > max_chars:
                paragraphs.extend(_split_long_paragraph(paragraph, max_chars))
            else:
                paragraphs.append(paragraph)

        pending: list[_Paragraph] = []
        size = 0
        for paragraph in paragraphs:
            if pending and size + len(paragraph.text) + 2 > max_chars:
                chunks.append(_emit(pending, rel_posix, project, len(chunks)))
                tail = pending[-1]
                pending = [tail] if len(tail.text) <= overlap_chars else []
                size = sum(len(p.text) + 2 for p in pending)
            pending.append(paragraph)
            size += len(paragraph.text) + 2
        if pending:
            chunks.append(_emit(pending, rel_posix, project, len(chunks)))
    return chunks


def _emit(paragraphs: list[_Paragraph], rel: str, project: str, index: int) -> Chunk:
    return Chunk(
        path=rel,
        project=project,
        start_line=paragraphs[0].start_line,
        end_line=paragraphs[-1].end_line,
        text="\n\n".join(p.text for p in paragraphs),
        index=index,
    )


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Manifest:
    """SQLite manifest mapping corpus-relative path -> content hash, so
    re-indexing only touches changed files."""

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get_hash(self, path: str) -> str | None:
        row = self._conn.execute(
            "SELECT hash FROM files WHERE path = ?", (path,)
        ).fetchone()
        return row[0] if row else None

    def upsert(self, path: str, content_hash: str, chunk_count: int) -> None:
        self._conn.execute(
            """
            INSERT INTO files (path, hash, chunk_count, indexed_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                hash = excluded.hash,
                chunk_count = excluded.chunk_count,
                indexed_at = excluded.indexed_at
            """,
            (path, content_hash, chunk_count, datetime.now(timezone.utc).isoformat()),
        )
        self._conn.commit()

    def delete(self, path: str) -> None:
        self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
        self._conn.commit()

    def all_paths(self) -> set[str]:
        return {row[0] for row in self._conn.execute("SELECT path FROM files")}

    def close(self) -> None:
        self._conn.close()


@dataclass
class IngestPlan:
    to_index: list[Path]  # absolute paths needing (re-)embedding
    to_purge: list[str]  # relative paths that vanished from the corpus
    skipped: int  # files whose hash is unchanged


def plan_ingest(settings: Settings, manifest: Manifest, full: bool = False) -> IngestPlan:
    root = settings.required_corpus_root.resolve()
    seen: set[str] = set()
    to_index: list[Path] = []
    skipped = 0
    for path in iter_corpus_files(settings):
        rel = path.resolve().relative_to(root).as_posix()
        seen.add(rel)
        if not full and manifest.get_hash(rel) == file_hash(path):
            skipped += 1
        else:
            to_index.append(path)
    to_purge = sorted(manifest.all_paths() - seen)
    return IngestPlan(to_index=to_index, to_purge=to_purge, skipped=skipped)
