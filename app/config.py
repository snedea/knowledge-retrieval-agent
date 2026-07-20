from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Skipped at any depth, in addition to hidden directories and EXCLUDE_DIRS.
ALWAYS_EXCLUDED_DIRS = {
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    "target",
    "vendor",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # The corpus is pure configuration: point it at any repo or any folder of
    # repos. None means "not configured yet"; indexing fails loudly, while
    # query/health (which do not touch the filesystem) still work.
    corpus_root: Path | None = None
    include_only: str = ""
    exclude_dirs: str = ""
    max_file_kb: int = 200
    # Office documents (pdf/docx/pptx/xlsx) are binary and legitimately
    # large; they get their own size cap (100 MB).
    office_max_file_kb: int = 102400

    ollama_host: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"

    generation_backend: Literal["ollama", "claude"] = "ollama"
    generation_model: str = "llama3.2"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "doc_corpus"

    top_k: int = 5
    # Calibrated for nomic-embed-text with task prefixes: unrelated text
    # bottoms out around 0.55-0.60 cosine, genuinely relevant chunks score
    # 0.70+. Below this the agent refuses and escalates to an SME.
    score_threshold: float = 0.65
    api_port: int = 8000
    manifest_path: Path = Path("manifest.db")

    # SME-verified knowledge layer. knowledge_db holds curated facts with a
    # draft -> golden -> retired lifecycle; golden facts are embedded
    # into "<qdrant_collection>_facts" and take priority over doc retrieval.
    knowledge_db: Path = Path("knowledge.db")
    fact_top_k: int = 3
    # When the best hallmarked fact matches this strongly, return the SME's
    # answer verbatim instead of letting the LLM re-synthesize (and possibly
    # garble) it.
    fact_direct_threshold: float = 0.80
    # SME registry, portable across environments. Comma-separated entries of
    # "Name:domain|domain". Empty = anyone may confirm facts.
    # Example: SMES=Ada:infra|docker,Sam:household
    smes: str = ""

    @property
    def required_corpus_root(self) -> Path:
        if self.corpus_root is None:
            raise RuntimeError(
                "CORPUS_ROOT is not set. Copy example.env to .env and point "
                "CORPUS_ROOT at the repo (or folder of repos) you want to index."
            )
        return self.corpus_root

    @property
    def include_only_list(self) -> list[str]:
        return [p.strip() for p in self.include_only.split(",") if p.strip()]

    @property
    def excluded_dir_names(self) -> set[str]:
        extra = {p.strip() for p in self.exclude_dirs.split(",") if p.strip()}
        return ALWAYS_EXCLUDED_DIRS | extra

    @property
    def resolved_manifest_path(self) -> Path:
        if self.manifest_path.is_absolute():
            return self.manifest_path
        return PROJECT_DIR / self.manifest_path

    @property
    def resolved_knowledge_db(self) -> Path:
        if self.knowledge_db.is_absolute():
            return self.knowledge_db
        return PROJECT_DIR / self.knowledge_db

    @property
    def facts_collection(self) -> str:
        return f"{self.qdrant_collection}_facts"

    @property
    def sme_registry(self) -> dict[str, list[str]]:
        registry: dict[str, list[str]] = {}
        for entry in self.smes.split(","):
            entry = entry.strip()
            if not entry:
                continue
            name, _, domains = entry.partition(":")
            registry[name.strip()] = [
                d.strip() for d in domains.split("|") if d.strip()
            ]
        return registry


@lru_cache
def get_settings() -> Settings:
    return Settings()
