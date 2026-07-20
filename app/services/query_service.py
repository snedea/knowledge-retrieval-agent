from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import Settings
from app.embed import OllamaEmbedder
from app.generate import generate_answer
from app.hallmark import FactIndex, KnowledgeBase, route_sme
from app.ingest import Manifest, chunk_file, file_hash, plan_ingest
from app.store import ScoredChunk, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    ref: int
    source: str  # path:start-end
    path: str
    project: str
    start_line: int
    end_line: int
    score: float


@dataclass
class QueryResult:
    answer: str
    refused: bool
    grounding: str  # golden | inline | context | none
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[ScoredChunk] = field(default_factory=list)
    routed_to: str = ""  # SME the question was escalated to, when refused
    question_id: int | None = None  # assay queue id, when refused


@dataclass
class IndexReport:
    indexed_files: int
    skipped_files: int
    purged_files: int
    chunks_embedded: int
    failed_files: int = 0  # extraction failures (corrupt/legacy office docs)


def make_embedder(settings: Settings) -> OllamaEmbedder:
    return OllamaEmbedder(settings.ollama_host, settings.embed_model)


def make_store(settings: Settings) -> VectorStore:
    return VectorStore(settings.qdrant_url, settings.qdrant_collection)


def make_fact_index(settings: Settings) -> FactIndex:
    return FactIndex(settings.qdrant_url, settings.facts_collection)


def _escalation_answer(routed_to: str, question_id: int) -> str:
    who = f"SME '{routed_to}'" if routed_to else "an SME (none registered yet)"
    return (
        "I don't know. The indexed documentation and hallmarked facts do not "
        f"cover this, so I will not guess. I have routed this question to {who} "
        f"as assay-queue item #{question_id}. Once they answer, the answer "
        "becomes a hallmarked fact and I will answer this automatically."
    )


def _fact_answer_text(statement: str) -> str:
    """Assay-queue facts are stored as 'Q: ...\nA: ...'; return just the
    SME's answer. Plain facts are returned as-is."""
    if statement.startswith("Q: ") and "\nA: " in statement:
        return statement.split("\nA: ", 1)[1].strip()
    return statement.strip()


def _fact_verbatim(best: ScoredChunk, retrieved: list[ScoredChunk]) -> QueryResult:
    """Answer with the SME's own words; no LLM re-synthesis."""
    return QueryResult(
        answer=_fact_answer_text(best.text),
        refused=False,
        grounding="golden",
        citations=[
            Citation(
                ref=1,
                source=best.source,
                path=best.path,
                project=best.project,
                start_line=0,
                end_line=0,
                score=best.score,
            )
        ],
        retrieved=retrieved,
    )


def _escalate(
    question: str, settings: Settings, retrieved: list[ScoredChunk]
) -> QueryResult:
    """No bullshit: refuse, route to the matching SME, remember the question."""
    kb = KnowledgeBase(settings.resolved_knowledge_db)
    try:
        routed_to = route_sme(question, settings.sme_registry)
        queued = kb.queue_question(question, routed_to)
    finally:
        kb.close()
    return QueryResult(
        answer=_escalation_answer(queued.routed_to, queued.id),
        refused=True,
        grounding="none",
        retrieved=retrieved,
        routed_to=queued.routed_to,
        question_id=queued.id,
    )


async def run_query(
    question: str,
    settings: Settings,
    top_k: int | None = None,
) -> QueryResult:
    embedder = make_embedder(settings)
    store = make_store(settings)
    fact_index = make_fact_index(settings)
    try:
        # Embed the question once; both searches share the vector.
        vector = (await embedder.embed([question], is_query=True))[0]
        fact_hits = [
            f
            for f in await fact_index.search(vector, settings.fact_top_k)
            if f.score >= settings.score_threshold
        ]
        docs = await store.search(vector, top_k or settings.top_k)

        supported = bool(fact_hits) or bool(
            docs and docs[0].score >= settings.score_threshold
        )
        if not supported:
            return _escalate(question, settings, retrieved=fact_hits + docs)

        # A strong hallmarked-fact match is answered with the SME's words
        # verbatim: no LLM re-synthesis that could garble a verified answer.
        if fact_hits and fact_hits[0].score >= settings.fact_direct_threshold:
            return _fact_verbatim(fact_hits[0], fact_hits + docs)

        # Golden facts outrank corpus docs: they come first in the context
        # and the system prompt declares them authoritative on conflict.
        chunks = fact_hits + docs
        answer = await generate_answer(question, chunks, settings)
        if answer.refused:
            if fact_hits:
                # An SME verified this knowledge; a generation model that
                # balks at using it must never discard it or reopen the
                # question. Fall back to the best fact verbatim.
                return _fact_verbatim(fact_hits[0], chunks)
            # Scores passed the gate but the model judged the context
            # off-topic. Same contract: no bullshit, escalate.
            return _escalate(question, settings, retrieved=chunks)
        citations = [
            Citation(
                ref=ref,
                source=chunks[ref - 1].source,
                path=chunks[ref - 1].path,
                project=chunks[ref - 1].project,
                start_line=chunks[ref - 1].start_line,
                end_line=chunks[ref - 1].end_line,
                score=chunks[ref - 1].score,
            )
            for ref in answer.citation_refs
        ]
        grounding = answer.grounding
        if fact_hits and any(chunks[ref - 1].kind == "fact" for ref in answer.citation_refs):
            grounding = "golden"
        return QueryResult(
            answer=answer.text,
            refused=answer.refused,
            grounding=grounding,
            citations=citations,
            retrieved=chunks,
        )
    finally:
        await embedder.aclose()
        await store.aclose()
        await fact_index.aclose()


async def run_index(settings: Settings, full: bool = False) -> IndexReport:
    embedder = make_embedder(settings)
    store = make_store(settings)
    manifest = Manifest(settings.resolved_manifest_path)
    root = settings.required_corpus_root.resolve()
    try:
        await embedder.check_model()
        if not await store.ping():
            raise RuntimeError(
                f"Qdrant is not reachable at {settings.qdrant_url}. "
                "Start it with: docker compose up -d qdrant"
            )
        await store.ensure_collection()

        plan = plan_ingest(settings, manifest, full=full)
        logger.info(
            "ingest plan: %d to index, %d unchanged, %d to purge",
            len(plan.to_index), plan.skipped, len(plan.to_purge),
        )

        chunks_embedded = 0
        failed = 0
        for n, path in enumerate(plan.to_index, start=1):
            rel = path.resolve().relative_to(root).as_posix()
            try:
                chunks = chunk_file(path, root)
            except RuntimeError:
                raise  # missing markitdown dependency: fail loudly, not per-file
            except Exception as exc:
                # A corrupt or unsupported document (e.g. legacy .doc) must
                # not sink the whole index run. Not recorded in the manifest,
                # so it is retried (and re-warned) on the next run.
                logger.warning("extraction failed, skipping %s: %s", rel, exc)
                failed += 1
                continue
            try:
                # Purge stale points first: the new chunking may produce
                # fewer chunks than the previous pass, and upsert alone
                # would leave orphans behind.
                await store.delete_by_path(rel)
                if chunks:
                    vectors = await embedder.embed([c.text for c in chunks])
                    await store.upsert(chunks, vectors)
            except RuntimeError as exc:
                # Embed and store both retry transients internally before
                # raising. If a dependency is gone entirely, abort: skipping
                # every remaining file as "failed" would be a silent
                # disaster. Otherwise skip this file like a conversion
                # failure; it is not recorded in the manifest, so the next
                # run retries it.
                if not await embedder.ping() or not await store.ping():
                    raise
                logger.warning("indexing failed, skipping %s: %s", rel, exc)
                failed += 1
                continue
            manifest.upsert(rel, file_hash(path), len(chunks))
            chunks_embedded += len(chunks)
            if n % 50 == 0:
                logger.info("indexed %d/%d files", n, len(plan.to_index))

        for rel in plan.to_purge:
            await store.delete_by_path(rel)
            manifest.delete(rel)

        return IndexReport(
            indexed_files=len(plan.to_index) - failed,
            skipped_files=plan.skipped,
            purged_files=len(plan.to_purge),
            chunks_embedded=chunks_embedded,
            failed_files=failed,
        )
    finally:
        manifest.close()
        await embedder.aclose()
        await store.aclose()


async def health(settings: Settings) -> dict[str, object]:
    embedder = make_embedder(settings)
    store = make_store(settings)
    try:
        ollama_ok = await embedder.ping()
        embed_model_ok = False
        if ollama_ok:
            try:
                await embedder.check_model()
                embed_model_ok = True
            except RuntimeError:
                embed_model_ok = False
        qdrant_ok = await store.ping()
        collection_ok = await store.collection_exists() if qdrant_ok else False
        return {
            "status": "ok" if (ollama_ok and embed_model_ok and qdrant_ok) else "degraded",
            "ollama": ollama_ok,
            "embed_model": settings.embed_model,
            "embed_model_present": embed_model_ok,
            "qdrant": qdrant_ok,
            "collection": settings.qdrant_collection,
            "collection_exists": collection_ok,
            "generation_backend": settings.generation_backend,
        }
    finally:
        await embedder.aclose()
        await store.aclose()
