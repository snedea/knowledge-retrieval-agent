from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings

# Importing markitdown (test_office's real-conversion test) side-loads the
# project .env into os.environ via its openai dependency's load_dotenv().
# Tests build Settings(_env_file=None) expecting defaults, so leaked env
# vars would silently override them. Scrub every Settings field per test.
_SETTINGS_ENV_VARS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        corpus_root=tmp_path / "corpus",
        manifest_path=tmp_path / "manifest.db",
        knowledge_db=tmp_path / "knowledge.db",
    )
