from __future__ import annotations

from pathlib import Path

import pytest

import app.ingest as ingest
from app.ingest import chunk_file, load_text

CONVERTED = """# Quarterly Review

The migration finished in March.

Budget was under by 4 percent.
"""


def test_office_files_are_converted_before_chunking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "proj").mkdir()
    doc = tmp_path / "proj" / "review.pdf"
    doc.write_bytes(b"%PDF-fake")
    monkeypatch.setattr(ingest, "_convert_office", lambda path: CONVERTED)

    chunks = chunk_file(doc, tmp_path)
    assert chunks
    assert chunks[0].project == "proj"
    assert chunks[0].path == "proj/review.pdf"
    # Line ranges refer to the CONVERTED text.
    assert chunks[0].start_line == 1
    assert "migration finished in March" in "".join(c.text for c in chunks)


def test_load_text_dispatches_on_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "_convert_office", lambda path: "converted")
    for name in ["a.pdf", "b.docx", "c.pptx", "d.xlsx", "e.doc", "f.ppt"]:
        assert load_text(tmp_path / name) == "converted"

    plain = tmp_path / "plain.md"
    plain.write_text("raw markdown", encoding="utf-8")
    assert load_text(plain) == "raw markdown"


def _write_minimal_docx(path: Path, paragraph: str) -> None:
    """A .docx is a zip; build the smallest one mammoth/markitdown can read."""
    import zipfile

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType='
        '"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document)


def test_real_docx_conversion_roundtrip(tmp_path: Path) -> None:
    """Real conversion through markitdown, no mocks."""
    path = tmp_path / "runbook.docx"
    _write_minimal_docx(path, "Backups run nightly at 02:00 and land on the NAS.")

    chunks = chunk_file(path, tmp_path)
    text = "\n".join(c.text for c in chunks)
    assert "Backups run nightly at 02:00" in text
