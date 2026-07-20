from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field

from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.hallmark import KnowledgeBase
from app.ingest import iter_corpus_files


@dataclass
class ProjectStats:
    project: str
    files: int
    chunks: int


@dataclass
class UnindexedProject:
    project: str
    files: int


@dataclass
class CoverageStats:
    eligible_files: int
    unindexed_files: int
    unindexed_projects: int
    top_unindexed: list[UnindexedProject]


@dataclass
class Stats:
    corpus_root: str
    include_only: list[str]
    embed_model: str
    generation_model: str
    indexed_files: int
    indexed_chunks: int
    last_indexed_at: str
    projects: list[ProjectStats]
    facts_by_status: dict[str, int]
    questions_by_status: dict[str, int]
    # None = collection does not exist; 0 = exists but empty.
    doc_points: int | None
    fact_points: int | None
    coverage: CoverageStats | None = field(default=None)


def _project_of_rel(rel_path: str) -> str:
    return rel_path.split("/", 1)[0] if "/" in rel_path else "(root)"


async def _point_count(client: AsyncQdrantClient, collection: str) -> int | None:
    if not await client.collection_exists(collection):
        return None
    info = await client.get_collection(collection)
    return info.points_count or 0


def _coverage(
    settings: Settings, indexed_paths: set[str], top_n: int
) -> CoverageStats:
    """Walk the WHOLE corpus (ignoring INCLUDE_ONLY) to measure what the
    agent has not indexed. Read-only, but walks every eligible file."""
    root = settings.required_corpus_root.resolve()
    full = settings.model_copy(update={"include_only": ""})
    eligible = 0
    unindexed_by_project: Counter[str] = Counter()
    for path in iter_corpus_files(full):
        eligible += 1
        rel = path.resolve().relative_to(root).as_posix()
        if rel not in indexed_paths:
            unindexed_by_project[_project_of_rel(rel)] += 1
    unindexed = sum(unindexed_by_project.values())
    return CoverageStats(
        eligible_files=eligible,
        unindexed_files=unindexed,
        unindexed_projects=len(
            [p for p in unindexed_by_project if p != "(root)"]
        ),
        top_unindexed=[
            UnindexedProject(project=proj, files=n)
            for proj, n in unindexed_by_project.most_common(top_n)
        ],
    )


async def collect_stats(
    settings: Settings, coverage: bool = False, top_n: int = 10
) -> Stats:
    """Read-only aggregation of everything the agent knows (manifest,
    knowledge DB, Qdrant) and, with coverage=True, what it does not."""
    rows: list[tuple[str, int, str]] = []
    # A missing manifest means "never indexed"; connecting anyway would
    # create an empty DB file, and stats must stay strictly read-only.
    if settings.resolved_manifest_path.exists():
        manifest_conn = sqlite3.connect(settings.resolved_manifest_path)
        try:
            rows = manifest_conn.execute(
                "SELECT path, chunk_count, indexed_at FROM files"
            ).fetchall()
        finally:
            manifest_conn.close()

    per_project: dict[str, ProjectStats] = {}
    indexed_paths: set[str] = set()
    last_indexed_at = ""
    for path, chunk_count, indexed_at in rows:
        indexed_paths.add(path)
        proj = _project_of_rel(path)
        entry = per_project.setdefault(proj, ProjectStats(proj, 0, 0))
        entry.files += 1
        entry.chunks += chunk_count
        last_indexed_at = max(last_indexed_at, indexed_at)

    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        facts_by_status = dict(Counter(f.status for f in kb.list_facts()))
        questions_by_status = dict(Counter(q.status for q in kb.list_questions()))
    finally:
        kb.close()

    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        doc_points = await _point_count(client, settings.qdrant_collection)
        fact_points = await _point_count(client, settings.facts_collection)
    finally:
        await client.close()

    return Stats(
        corpus_root=str(settings.required_corpus_root),
        include_only=settings.include_only_list,
        embed_model=settings.embed_model,
        generation_model=settings.generation_model,
        indexed_files=len(rows),
        indexed_chunks=sum(r[1] for r in rows),
        last_indexed_at=last_indexed_at,
        projects=sorted(
            per_project.values(), key=lambda p: p.chunks, reverse=True
        ),
        facts_by_status=facts_by_status,
        questions_by_status=questions_by_status,
        doc_points=doc_points,
        fact_points=fact_points,
        coverage=_coverage(settings, indexed_paths, top_n) if coverage else None,
    )
