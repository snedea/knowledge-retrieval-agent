from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services import facts_service, query_service, stats_service

app = FastAPI(
    title="Knowledge Retrieval Agent",
    description="RAG over a documentation corpus with file:line citations.",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    ref: int
    source: str
    path: str
    project: str
    start_line: int
    end_line: int
    score: float


class RetrievedOut(BaseModel):
    source: str
    project: str
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    grounding: str
    citations: list[CitationOut]
    retrieved: list[RetrievedOut]
    routed_to: str = ""
    question_id: int | None = None


class FactIn(BaseModel):
    statement: str = Field(min_length=3)
    sme: str = Field(min_length=1)
    topics: str = ""
    source: str = ""
    golden: bool = False


class SmeIn(BaseModel):
    sme: str = Field(min_length=1)


class AnswerIn(BaseModel):
    sme: str = Field(min_length=1)
    answer: str = Field(min_length=3)


class FactOut(BaseModel):
    id: int
    statement: str
    topics: str
    source: str
    status: str
    created_by: str
    created_at: str
    verified_by: str
    verified_at: str


class AnswerOut(FactOut):
    superseded_fact_ids: list[int] = []


class QuestionOut(BaseModel):
    id: int
    question: str
    routed_to: str
    status: str
    answer: str
    answered_by: str
    created_at: str
    answered_at: str


class ProjectStatsOut(BaseModel):
    project: str
    files: int
    chunks: int


class UnindexedProjectOut(BaseModel):
    project: str
    files: int


class CoverageOut(BaseModel):
    eligible_files: int
    unindexed_files: int
    unindexed_projects: int
    top_unindexed: list[UnindexedProjectOut]


class StatsOut(BaseModel):
    corpus_root: str
    include_only: list[str]
    embed_model: str
    generation_model: str
    indexed_files: int
    indexed_chunks: int
    last_indexed_at: str
    projects: list[ProjectStatsOut]
    facts_by_status: dict[str, int]
    questions_by_status: dict[str, int]
    doc_points: int | None
    fact_points: int | None
    coverage: CoverageOut | None = None


@app.get("/stats", response_model=StatsOut)
async def get_stats(coverage: bool = False) -> StatsOut:
    try:
        stats = await stats_service.collect_stats(get_settings(), coverage=coverage)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return StatsOut(
        corpus_root=stats.corpus_root,
        include_only=stats.include_only,
        embed_model=stats.embed_model,
        generation_model=stats.generation_model,
        indexed_files=stats.indexed_files,
        indexed_chunks=stats.indexed_chunks,
        last_indexed_at=stats.last_indexed_at,
        projects=[ProjectStatsOut(**vars(p)) for p in stats.projects],
        facts_by_status=stats.facts_by_status,
        questions_by_status=stats.questions_by_status,
        doc_points=stats.doc_points,
        fact_points=stats.fact_points,
        coverage=CoverageOut(
            eligible_files=stats.coverage.eligible_files,
            unindexed_files=stats.coverage.unindexed_files,
            unindexed_projects=stats.coverage.unindexed_projects,
            top_unindexed=[
                UnindexedProjectOut(**vars(u)) for u in stats.coverage.top_unindexed
            ],
        )
        if stats.coverage
        else None,
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    settings = get_settings()
    try:
        result = await query_service.run_query(
            request.question, settings, top_k=request.top_k
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return QueryResponse(
        answer=result.answer,
        refused=result.refused,
        grounding=result.grounding,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        retrieved=[
            RetrievedOut(
                source=r.source, project=r.project, score=r.score, text=r.text
            )
            for r in result.retrieved
        ],
        routed_to=result.routed_to,
        question_id=result.question_id,
    )


@app.get("/health")
async def health() -> dict[str, object]:
    return await query_service.health(get_settings())


@app.get("/facts", response_model=list[FactOut])
async def get_facts(status: str | None = None) -> list[FactOut]:
    facts = facts_service.list_facts(get_settings(), status)
    return [FactOut(**vars(f)) for f in facts]


@app.post("/facts", response_model=FactOut)
async def post_fact(fact: FactIn) -> FactOut:
    try:
        created = await facts_service.add_fact(
            fact.statement,
            fact.sme,
            get_settings(),
            topics=fact.topics,
            source=fact.source,
            golden=fact.golden,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FactOut(**vars(created))


@app.post("/facts/{fact_id}/hallmark", response_model=FactOut)
async def post_hallmark(fact_id: int, body: SmeIn) -> FactOut:
    try:
        fact = await facts_service.hallmark_fact(fact_id, body.sme, get_settings())
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FactOut(**vars(fact))


@app.post("/facts/{fact_id}/retire", response_model=FactOut)
async def post_retire(fact_id: int) -> FactOut:
    try:
        fact = await facts_service.retire_fact(fact_id, get_settings())
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FactOut(**vars(fact))


@app.get("/questions", response_model=list[QuestionOut])
async def get_questions(status: str | None = None) -> list[QuestionOut]:
    questions = facts_service.list_questions(get_settings(), status)
    return [QuestionOut(**vars(q)) for q in questions]


@app.post("/questions/{question_id}/answer", response_model=AnswerOut)
async def post_answer(question_id: int, body: AnswerIn) -> AnswerOut:
    try:
        fact, retired = await facts_service.answer_question(
            question_id, body.sme, body.answer, get_settings()
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnswerOut(**vars(fact), superseded_fact_ids=[f.id for f in retired])
