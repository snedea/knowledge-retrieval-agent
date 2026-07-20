from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import AsyncQdrantClient, models

from app.store import EMBEDDING_DIM, ScoredChunk

# Hallmark: the SME-verified knowledge layer.
# Facts move draft -> golden -> retired. Only GOLDEN (hallmarked) facts are
# embedded into the facts collection, so drafts can never surface in answers.
# Golden facts outrank ordinary document retrieval and are labeled with the
# SME who stamped them. Questions the agent cannot answer go to the assay
# queue, routed to an SME; an answered question becomes a golden fact.

STATUS_DRAFT = "draft"
STATUS_GOLDEN = "golden"
STATUS_RETIRED = "retired"
FACT_STATUSES = {STATUS_DRAFT, STATUS_GOLDEN, STATUS_RETIRED}

QUESTION_OPEN = "open"
QUESTION_ANSWERED = "answered"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Fact:
    id: int
    statement: str
    topics: str
    source: str
    status: str
    created_by: str
    created_at: str
    verified_by: str
    verified_at: str


@dataclass
class QueuedQuestion:
    id: int
    question: str
    routed_to: str
    status: str
    answer: str
    answered_by: str
    created_at: str
    answered_at: str


class KnowledgeBase:
    """SQLite store for Hallmark facts and the assay queue."""

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                statement TEXT NOT NULL,
                topics TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'draft',
                created_by TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                verified_by TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL UNIQUE,
                routed_to TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open',
                answer TEXT NOT NULL DEFAULT '',
                answered_by TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                answered_at TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._conn.commit()

    # -- facts ------------------------------------------------------------

    def add_fact(
        self,
        statement: str,
        created_by: str,
        topics: str = "",
        source: str = "",
        status: str = STATUS_DRAFT,
    ) -> Fact:
        if status not in FACT_STATUSES:
            raise ValueError(f"invalid fact status: {status}")
        cursor = self._conn.execute(
            """
            INSERT INTO facts (statement, topics, source, status, created_by,
                               created_at, verified_by, verified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                statement,
                topics,
                source,
                status,
                created_by,
                _now(),
                created_by if status == STATUS_GOLDEN else "",
                _now() if status == STATUS_GOLDEN else "",
            ),
        )
        self._conn.commit()
        fact = self.get_fact(cursor.lastrowid or 0)
        assert fact is not None
        return fact

    def get_fact(self, fact_id: int) -> Fact | None:
        row = self._conn.execute(
            "SELECT id, statement, topics, source, status, created_by, "
            "created_at, verified_by, verified_at FROM facts WHERE id = ?",
            (fact_id,),
        ).fetchone()
        return Fact(*row) if row else None

    def hallmark_fact(self, fact_id: int, sme: str) -> Fact:
        fact = self.get_fact(fact_id)
        if fact is None:
            raise ValueError(f"no fact with id {fact_id}")
        self._conn.execute(
            "UPDATE facts SET status = ?, verified_by = ?, verified_at = ? WHERE id = ?",
            (STATUS_GOLDEN, sme, _now(), fact_id),
        )
        self._conn.commit()
        updated = self.get_fact(fact_id)
        assert updated is not None
        return updated

    def retire_fact(self, fact_id: int) -> Fact:
        fact = self.get_fact(fact_id)
        if fact is None:
            raise ValueError(f"no fact with id {fact_id}")
        self._conn.execute(
            "UPDATE facts SET status = ? WHERE id = ?", (STATUS_RETIRED, fact_id)
        )
        self._conn.commit()
        updated = self.get_fact(fact_id)
        assert updated is not None
        return updated

    def list_facts(self, status: str | None = None) -> list[Fact]:
        query = (
            "SELECT id, statement, topics, source, status, created_by, "
            "created_at, verified_by, verified_at FROM facts"
        )
        params: tuple[object, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        return [Fact(*row) for row in self._conn.execute(query + " ORDER BY id", params)]

    # -- assay queue -------------------------------------------------------

    def queue_question(self, question: str, routed_to: str) -> QueuedQuestion:
        """Add a question to the assay queue; idempotent on question text.

        Reaching this at all means the agent could NOT answer the question,
        so on conflict the existing row is reopened and re-routed: a question
        answered earlier whose golden fact was later retired must come back
        to the SME instead of rotting as 'answered' forever."""
        self._conn.execute(
            """
            INSERT INTO questions (question, routed_to, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(question) DO UPDATE SET
                status = 'open',
                routed_to = excluded.routed_to
            """,
            (question, routed_to, _now()),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id, question, routed_to, status, answer, answered_by, "
            "created_at, answered_at FROM questions WHERE question = ?",
            (question,),
        ).fetchone()
        return QueuedQuestion(*row)

    def get_question(self, question_id: int) -> QueuedQuestion | None:
        row = self._conn.execute(
            "SELECT id, question, routed_to, status, answer, answered_by, "
            "created_at, answered_at FROM questions WHERE id = ?",
            (question_id,),
        ).fetchone()
        return QueuedQuestion(*row) if row else None

    def list_questions(self, status: str | None = None) -> list[QueuedQuestion]:
        query = (
            "SELECT id, question, routed_to, status, answer, answered_by, "
            "created_at, answered_at FROM questions"
        )
        params: tuple[object, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        return [
            QueuedQuestion(*row)
            for row in self._conn.execute(query + " ORDER BY id", params)
        ]

    def answer_question(self, question_id: int, sme: str, answer: str) -> Fact:
        """SME answers a queued question: the answer becomes a GOLDEN fact and
        the question is closed. Future similar questions hit the fact."""
        queued = self.get_question(question_id)
        if queued is None:
            raise ValueError(f"no queued question with id {question_id}")
        fact = self.add_fact(
            statement=f"Q: {queued.question}\nA: {answer}",
            created_by=sme,
            source=f"assay-queue#{question_id}",
            status=STATUS_GOLDEN,
        )
        self._conn.execute(
            "UPDATE questions SET status = ?, answer = ?, answered_by = ?, "
            "answered_at = ? WHERE id = ?",
            (QUESTION_ANSWERED, answer, sme, _now(), question_id),
        )
        self._conn.commit()
        return fact

    def close(self) -> None:
        self._conn.close()


def route_sme(question: str, registry: dict[str, list[str]]) -> str:
    """Pick the SME whose domains best match the question; fall back to the
    first registered SME. Empty registry routes to '' (unassigned)."""
    lowered = question.lower()
    for name, domains in registry.items():
        if any(domain.lower() in lowered for domain in domains):
            return name
    return next(iter(registry), "")


def validate_sme(sme: str, registry: dict[str, list[str]]) -> None:
    """Only registered SMEs may stamp facts, when a registry is configured."""
    if registry and sme not in registry:
        known = ", ".join(registry) or "(none)"
        raise ValueError(
            f"'{sme}' is not a registered SME. Registered: {known}. "
            "Add them to SMES in .env to allow them to hallmark facts."
        )


class FactIndex:
    """Qdrant collection holding ONLY golden facts."""

    def __init__(self, url: str, collection: str) -> None:
        self.collection = collection
        self._client = AsyncQdrantClient(url=url)

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self.collection):
            return
        await self._client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM, distance=models.Distance.COSINE
            ),
        )

    @staticmethod
    def _point_id(fact_id: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hallmark-fact#{fact_id}"))

    async def upsert_fact(self, fact: Fact, vector: list[float]) -> None:
        if fact.status != STATUS_GOLDEN:
            raise ValueError("only golden facts may enter the fact index")
        await self.ensure_collection()
        await self._client.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(
                    id=self._point_id(fact.id),
                    vector=vector,
                    payload={
                        "fact_id": fact.id,
                        "statement": fact.statement,
                        "verified_by": fact.verified_by,
                        "verified_at": fact.verified_at,
                        "topics": fact.topics,
                    },
                )
            ],
        )

    async def delete_fact(self, fact_id: int) -> None:
        if not await self._client.collection_exists(self.collection):
            return
        await self._client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=[self._point_id(fact_id)]),
        )

    async def search(self, vector: list[float], top_k: int) -> list[ScoredChunk]:
        if not await self._client.collection_exists(self.collection):
            return []
        response = await self._client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            with_payload=True,
        )
        results: list[ScoredChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                ScoredChunk(
                    path=f"hallmark-fact#{payload.get('fact_id', '?')}",
                    project="(hallmarked)",
                    start_line=0,
                    end_line=0,
                    text=payload.get("statement", ""),
                    score=float(point.score),
                    kind="fact",
                    verified_by=payload.get("verified_by", ""),
                )
            )
        return results

    async def aclose(self) -> None:
        await self._client.close()
