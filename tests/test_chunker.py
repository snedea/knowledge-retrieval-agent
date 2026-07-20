from __future__ import annotations

from pathlib import Path

from app.ingest import chunk_file

DOC = """# Title

Intro paragraph one.

## Section A

Alpha paragraph.

Beta paragraph.

## Section B

Gamma paragraph.
"""


def test_chunks_have_correct_line_ranges(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(DOC, encoding="utf-8")
    chunks = chunk_file(doc, tmp_path)
    assert chunks
    lines = DOC.split("\n")
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        # The chunk's first and last lines must be real file lines.
        first = chunk.text.split("\n")[0]
        last = chunk.text.split("\n")[-1]
        assert lines[chunk.start_line - 1] == first
        assert lines[chunk.end_line - 1] == last


def test_sections_split_on_headings(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(DOC, encoding="utf-8")
    chunks = chunk_file(doc, tmp_path, max_chars=40)
    texts = [c.text for c in chunks]
    # Headings start new chunks: no chunk contains two heading lines.
    for text in texts:
        heading_count = sum(1 for ln in text.split("\n") if ln.startswith("#"))
        assert heading_count <= 1


def test_max_chars_respected_for_multi_paragraph_chunks(tmp_path: Path) -> None:
    paragraphs = "\n\n".join(f"Paragraph number {i} with some text." for i in range(30))
    doc = tmp_path / "doc.md"
    doc.write_text(paragraphs, encoding="utf-8")
    chunks = chunk_file(doc, tmp_path, max_chars=120, overlap_chars=0)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 120


def test_long_single_paragraph_is_split(tmp_path: Path) -> None:
    long_paragraph = "\n".join(f"line {i} " + "x" * 50 for i in range(40))
    doc = tmp_path / "doc.md"
    doc.write_text(long_paragraph, encoding="utf-8")
    chunks = chunk_file(doc, tmp_path, max_chars=300, overlap_chars=0)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 40


def test_project_attribution(tmp_path: Path) -> None:
    (tmp_path / "myproject").mkdir()
    nested = tmp_path / "myproject" / "README.md"
    nested.write_text("# Hi\n\nText.\n", encoding="utf-8")
    root_file = tmp_path / "CLAUDE.md"
    root_file.write_text("# Root\n\nText.\n", encoding="utf-8")
    assert chunk_file(nested, tmp_path)[0].project == "myproject"
    assert chunk_file(root_file, tmp_path)[0].project == "(root)"
