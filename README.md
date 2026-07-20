# Knowledge Retrieval Agent

A portable RAG agent you point at any documentation corpus (one repo or a
whole folder of repos) and then converse with. Answers come with file:line
citations. When retrieval cannot support an answer, the agent does not guess:
it says "I don't know", routes the question to the right subject matter
expert, and, once the SME answers, knows the answer forever.

Two layers of knowledge:

1. **Corpus docs** (unverified): `*.md`, `README*`, `CLAUDE.md`,
   `.md`/`.txt`/`.rst` under any `docs/` directory, plus office documents
   anywhere in the tree: `.pdf`, `.docx`, `.pptx`, `.xlsx` (and best-effort
   legacy `.doc`/`.ppt`). Office formats are converted to markdown text via
   `markitdown` before chunking; their `file:line` citations refer to the
   extracted text, not the original page layout. Files that fail conversion
   are skipped with a warning (`failed=N` in the index report), never crash
   the run. Source code is intentionally not indexed: this agent answers
   from documentation; use a code-analysis tool for code.
2. **Hallmark** (SME-verified): curated facts with a draft -> golden ->
   retired lifecycle. Golden ("hallmarked") facts carry the SME's name and
   outrank corpus docs; on conflict, the hallmarked fact wins.

## Hallmark: the SME-verified knowledge layer

Named after the assay-office stamp that certifies gold. How knowledge gets
hallmarked:

- An SME adds a fact directly (`facts add ... --golden`), or
- A fact is drafted (`facts add`, status `draft`, invisible to the agent)
  and later stamped (`facts hallmark <id> --sme <name>`), or
- The agent hits a question it cannot answer, refuses, and files it in the
  **assay queue** routed to the matching SME. `questions answer <id> --sme
  <name> "..."` turns the SME's answer into a golden fact. The agent then
  answers that question (and similar ones) automatically, verbatim, with the
  SME's name on it. Re-answering a question supersedes: earlier golden facts
  minted from the same question are auto-retired so the stale answer cannot
  outrank the new one.

The SME registry is configuration, so the whole system is portable:

```
SMES=Ada:infra|docker,Sam:household
```

Questions are routed to the SME whose domain keywords match, else the first
registered SME. Only registered SMEs may hallmark facts (empty registry =
anyone may).

Answer grounding levels, in priority order:

| Grounding | Meaning |
|---|---|
| `golden` | Backed by a hallmarked fact. A strong match (>= `FACT_DIRECT_THRESHOLD`) returns the SME's answer verbatim, no LLM involved. |
| `inline` | LLM answer with per-claim `[n]` citations into retrieved doc chunks. |
| `context` | LLM answer; citations refer to the whole retrieved context (the model failed to cite inline). |
| `none` | Refused. Question escalated to the assay queue. |

## Architecture

```
                    +-----------------+
 corpus (any repo) -| ingest + chunk  |--- SQLite manifest (incremental)
                    +--------+--------+
                             | nomic-embed-text (host Ollama)
                             v
                    Qdrant: <collection>        Qdrant: <collection>_facts
                       (unverified docs)           (golden facts only)
                             ^                          ^
                             |     query embedding      |
                          +--+--------------------------+--+
                          |        query service           |
                          |  facts first, docs second      |
                          |  refuse + escalate if weak     |
                          +--+------------------------+----+
                             | llama3.2 / claude      | verbatim if strong
                             v                        v   fact match
                        cited answer            SME's own words
```

- `app/ingest.py` walks the corpus, chunks on headings/paragraphs (~1600
  chars) with line ranges, and keeps a SQLite manifest of content hashes so
  re-indexing only re-embeds changed files and purges deleted ones.
- `app/hallmark.py` is the fact store (SQLite) + fact index (Qdrant) + SME
  routing. Drafts are never embedded, so they can never surface.
- `app/services/` orchestrates; `app/api.py` (FastAPI) and `app/cli.py` are
  thin front-ends over the same services.

## Run it

Prereqs: Docker, and Ollama running on the host with the models pulled:

```bash
ollama pull nomic-embed-text   # embeddings (required)
ollama pull llama3.2           # generation (default backend)
```

Setup:

```bash
cp example.env .env            # then set CORPUS_ROOT (required) and SMES
docker compose up -d           # qdrant + api; api waits for qdrant health
curl localhost:8000/health     # all true = ready

python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.cli index          # build the index (incremental)
.venv/bin/python -m app.cli query "How is remote access secured?"
```

Point it at a different corpus tomorrow: change `CORPUS_ROOT` in `.env`
(plus, ideally, a fresh `QDRANT_COLLECTION` and `MANIFEST_PATH`), re-run
`index`, done. Nothing in the code knows about any particular corpus.

### CLI

```bash
python -m app.cli index [--full] [--corpus-root PATH]
python -m app.cli query "question" [--top-k N]
python -m app.cli facts add "statement" --sme NAME [--topics t1,t2] [--golden]
python -m app.cli facts hallmark ID --sme NAME
python -m app.cli facts retire ID
python -m app.cli facts list [--status draft|golden|retired]
python -m app.cli questions list [--status open|answered]
python -m app.cli questions answer ID "the answer" --sme NAME
python -m app.cli stats [--coverage]
```

`stats` is a read-only summary of what the agent knows: indexed files/chunks
per project, hallmarked facts by status, assay-queue counts, and Qdrant point
counts. `--coverage` additionally walks the whole corpus (ignoring
`INCLUDE_ONLY`) to report eligible-but-unindexed files per project — slower,
seconds to minutes on a large monorepo.

### HTTP API (the chat-bridge surface)

| Endpoint | Purpose |
|---|---|
| `POST /query` | `{question, top_k?}` -> answer, grounding, citations, retrieved, and `routed_to`/`question_id` when escalated |
| `GET /health` | Ollama + embed model + Qdrant + collection status |
| `GET /stats?coverage=` | What the agent knows: index totals per project, facts/questions by status, Qdrant point counts; `coverage=true` adds unindexed-corpus breakdown (host CLI only — the container has no corpus mount, so it returns 503) |
| `GET /facts?status=` | List facts |
| `POST /facts` | Add a fact (`golden: true` hallmarks immediately) |
| `POST /facts/{id}/hallmark` | `{sme}` stamps a draft golden |
| `POST /facts/{id}/retire` | Remove a fact from circulation |
| `GET /questions?status=` | Assay queue |
| `POST /questions/{id}/answer` | `{sme, answer}` -> golden fact + `superseded_fact_ids` (earlier facts from the same question, auto-retired) |

Indexing runs on the host (the container does not mount the corpus). The
`state/` directory (knowledge.db facts + assay queue, manifest.db index
manifest) is bind-mounted, so the host CLI and the containerized API share
both.

## Configuration

All via `.env`; see `example.env` for full documentation. Key vars:
`CORPUS_ROOT` (required), `INCLUDE_ONLY`, `EXCLUDE_DIRS`, `MAX_FILE_KB`,
`OFFICE_MAX_FILE_KB`, `OLLAMA_HOST`, `EMBED_MODEL`, `GENERATION_BACKEND` (`ollama`|`claude`),
`GENERATION_MODEL`, `ANTHROPIC_API_KEY`/`ANTHROPIC_MODEL`, `QDRANT_URL`,
`QDRANT_COLLECTION`, `TOP_K`, `SCORE_THRESHOLD`, `FACT_TOP_K`,
`FACT_DIRECT_THRESHOLD`, `SMES`, `KNOWLEDGE_DB`, `MANIFEST_PATH`, `API_PORT`.

`SCORE_THRESHOLD=0.65` is calibrated for nomic-embed-text with task
prefixes: unrelated text scores ~0.55-0.60 cosine, relevant chunks 0.70+.

Generation quality scales with the model: `llama3.2` (3B, default) answers
grounded questions but sometimes over-refuses or drops inline citations
(falling back to `context` grounding). `GENERATION_MODEL=gemma4` or
`GENERATION_BACKEND=claude` judge borderline context better. The refusal
and citation contracts are enforced structurally either way; a weak model
degrades to more escalations, never to fabrication.

## Testing

Three layers, from "is the code right" to "is the agent honest". Green
tests alone do not mean the agent is good -- they mean the machinery works.
The eval measures whether the *index* is good, and the behavioral contract
is what you check by hand when something feels off.

### 1. Unit suite (tests the code)

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q            # 41 tests, ~1s, no services needed
```

Covers chunking, corpus walking, manifest incrementality, office
conversion, hallmark lifecycle (draft/golden/retired, supersede-on-reanswer),
query grounding decisions, and stats aggregation. External services
(Ollama, Qdrant) are faked; the suite runs cold.

### 2. Retrieval eval (tests the index)

```bash
cp eval/questions.example.yaml eval/questions.yaml   # then write YOUR set
.venv/bin/python eval/run_eval.py                    # hit@k, recall@k, MRR
```

`eval/questions.yaml` is a hand-written set of question -> expected-source
pairs for YOUR corpus: for each question, the file a correct retrieval
MUST surface. Pure vector search, no LLM, no side effects -- safe to run
anytime. (Reference point: on the author's ~1,700-chunk corpus a 12-question
set scores 12/12 hit@5, MRR 0.77.)

Maintenance ritual: whenever you widen `INCLUDE_ONLY` or change the embed
model, add a few questions for the new material and re-run. A `MISS` means
retrieval regressed; falling MRR means the right answers are drifting down
the ranking. Write a fresh set when pointing at a new corpus — start from
`eval/questions.example.yaml`.

### 3. Behavioral contract (tests the agent end-to-end)

The agent's contract: **cite when it knows, refuse when it doesn't, learn
when taught.** Four manual checks, in order:

```bash
# 1. KNOWS: ask something your indexed docs clearly cover; expect an
#    answer with a citation. The test is the citation, not the prose:
#    open the cited file:line and confirm it supports the answer.
#    Wrong citation = finding.
.venv/bin/python -m app.cli query "How do I deploy this service?"

# 2. REFUSES: expect "I don't know ... routed to SME ... assay-queue #N".
#    Refusal IS success here; a broken RAG agent would invent an answer.
.venv/bin/python -m app.cli query "What is my mother's maiden name?"

# 3. LEARNS: answer #N as the SME, re-ask, expect your exact words back
#    with "Grounding: golden".
.venv/bin/python -m app.cli questions answer <N> "Smith." --sme Ada
.venv/bin/python -m app.cli query "What is my mother's maiden name?"

# 4. Clean up the toy fact.
.venv/bin/python -m app.cli facts retire <fact-id>
```

To see exactly what has been indexed (the agent's raw reading list):
`stats` for the per-project rollup, or the manifest directly:

```bash
sqlite3 state/manifest.db "SELECT path, chunk_count FROM files ORDER BY path;"
```

If a file is not in the manifest, the agent has never read it; run
`stats --coverage` to see what is eligible but unindexed.

### Behavior note: the 0.65-0.80 fact band

A golden fact scoring between `SCORE_THRESHOLD` (0.65) and
`FACT_DIRECT_THRESHOLD` (0.80) is handed to the generation model as
context rather than returned verbatim. If the model then refuses to use
it (small local models sometimes balk), the agent falls back to the best
golden fact verbatim instead of escalating -- SME-verified knowledge is
never discarded, and an answered question is never reopened, because a
generation model got cold feet. (Fixed 2026-07-19 after live testing
caught llama3.2 discarding a fact retrieved at 0.787; the escalate-and-
reopen path now only fires when no golden fact passed the support gate.)

## Non-goals (MVP) and phase-2 hooks

- **Chat bridge** (Teams/Slack): deliberately out of scope for now; `POST /query` is the
  integration surface the bridge will call.
- **Fact mining**: automatically extracting candidate facts
  from the corpus and queueing them for SME review ("is this true?"). The
  assay queue and draft status are the landing zone for this pipeline.
- Source-code indexing, auth/multi-user, web UI, reranking, hybrid search,
  multi-hop retrieval.

## Project files

- `state/` (gitignored) -- knowledge.db (facts + assay queue) and
  manifest.db (ingest manifest); bind-mounted into the container so host
  CLI and API share both
- `eval/questions.yaml` (write your own) -- retrieval eval set for your
  corpus; start from `eval/questions.example.yaml`
