from __future__ import annotations

import re
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.store import ScoredChunk

REFUSAL_TEXT = (
    "The indexed documentation does not cover this question. "
    "No retrieved passage scored above the confidence threshold, so I will not "
    "guess. Try rephrasing, or re-index if the docs changed recently."
)

SYSTEM_PROMPT = (
    "You answer questions about a documentation corpus. Use ONLY the "
    "numbered context blocks provided. After every factual claim, cite the "
    "block it came from as [n]. Do not use outside knowledge. Blocks marked "
    "HALLMARKED FACT are verified by a subject matter expert and are "
    "authoritative: if any other block conflicts with a hallmarked fact, the "
    "hallmarked fact wins and you must say the other source appears outdated. "
    "Only if NONE of the numbered blocks contain information relevant to the "
    "question, reply with exactly NOT_COVERED and nothing else."
)

NOT_COVERED_SENTINEL = "NOT_COVERED"

CITATION_RE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class Answer:
    text: str
    refused: bool
    citation_refs: list[int] = field(default_factory=list)  # 1-based chunk refs
    grounding: str = "none"  # inline | context | none


def build_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        if chunk.kind == "fact":
            label = (
                f"[{i}] HALLMARKED FACT, authoritative "
                f"(SME-verified by {chunk.verified_by})"
            )
        else:
            label = f"[{i}] unverified corpus doc (source: {chunk.source})"
        blocks.append(f"{label}\n{chunk.text}")
    context = "\n\n---\n\n".join(blocks)
    return f"Context blocks:\n\n{context}\n\nQuestion: {question}\n\nAnswer with [n] citations:"


def parse_citation_refs(text: str, n_chunks: int) -> list[int]:
    refs: list[int] = []
    for match in CITATION_RE.finditer(text):
        ref = int(match.group(1))
        if 1 <= ref <= n_chunks and ref not in refs:
            refs.append(ref)
    return refs


async def generate_answer(
    question: str, chunks: list[ScoredChunk], settings: Settings
) -> Answer:
    """Synthesize an answer from retrieved chunks. Refuses BEFORE calling any
    LLM when retrieval is empty or the best score is below the threshold; a
    small local model cannot be trusted to refuse on its own."""
    if not chunks or chunks[0].score < settings.score_threshold:
        return Answer(text=REFUSAL_TEXT, refused=True)

    prompt = build_prompt(question, chunks)
    if settings.generation_backend == "claude":
        text = await _claude_chat(prompt, settings)
    else:
        text = await _ollama_chat(prompt, settings)

    # Secondary refusal gate: retrieval scores passed the threshold but the
    # model judged the context off-topic (the system prompt makes it emit
    # this sentinel). Treat it as a refusal so the caller can escalate.
    if NOT_COVERED_SENTINEL in text:
        return Answer(text=REFUSAL_TEXT, refused=True)

    refs = parse_citation_refs(text, len(chunks))
    # Grounding contract: inline [n] refs are the goal. If the model produced
    # none, fall back to context-level grounding (all retrieved chunks are the
    # citations) rather than presenting an uncited answer as grounded.
    if refs:
        return Answer(text=text, refused=False, citation_refs=refs, grounding="inline")
    return Answer(
        text=text,
        refused=False,
        citation_refs=list(range(1, len(chunks) + 1)),
        grounding="context",
    )


async def _ollama_chat(prompt: str, settings: Settings) -> str:
    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.post(
                f"{settings.ollama_host.rstrip('/')}/api/chat",
                json={
                    "model": settings.generation_model,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama is not reachable at {settings.ollama_host} ({exc}). "
                "Start it on the host with: ollama serve"
            ) from exc
        if response.status_code == 404:
            raise RuntimeError(
                f"Generation model '{settings.generation_model}' is not pulled. "
                f"Run: ollama pull {settings.generation_model}"
            )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


async def _claude_chat(prompt: str, settings: Settings) -> str:
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "GENERATION_BACKEND=claude requires ANTHROPIC_API_KEY in .env"
        )
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": settings.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": settings.anthropic_model,
                "max_tokens": 1024,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        response.raise_for_status()
        blocks = response.json()["content"]
        return "".join(b["text"] for b in blocks if b["type"] == "text").strip()
