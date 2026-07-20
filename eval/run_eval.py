"""Retrieval eval harness.

Retrieval-only (no LLM generation), so it is fast and deterministic: for each
question, embed it, search the index, and check whether the expected source
files appear in the top-k results. Reports hit@k, recall@k and MRR.

Usage: python eval/run_eval.py [--top-k N] [--questions eval/questions.yaml]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.retrieve import retrieve  # noqa: E402
from app.services.query_service import make_embedder, make_store  # noqa: E402


async def run(questions_path: Path, top_k: int | None) -> int:
    settings = get_settings()
    k = top_k or settings.top_k
    entries = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    if not entries:
        print("error: no questions in", questions_path, file=sys.stderr)
        return 1

    embedder = make_embedder(settings)
    store = make_store(settings)
    hits = 0
    recall_sum = 0.0
    mrr_sum = 0.0
    try:
        await embedder.check_model()
        for i, entry in enumerate(entries, start=1):
            question = entry["question"]
            expected: list[str] = entry["expected_sources"]
            results = await retrieve(question, k, embedder, store)
            paths = [r.path for r in results]

            found = [e for e in expected if any(e in p for p in paths)]
            recall = len(found) / len(expected)
            hit = bool(found)
            rank = 0
            for pos, p in enumerate(paths, start=1):
                if any(e in p for e in expected):
                    rank = pos
                    break

            hits += hit
            recall_sum += recall
            mrr_sum += (1.0 / rank) if rank else 0.0
            status = "HIT " if hit else "MISS"
            top = f"{paths[0]} ({results[0].score:.3f})" if results else "(nothing)"
            print(f"{status} q{i:02d} recall={recall:.2f} top1={top}")
            if not hit:
                print(f"       question: {question}")
                print(f"       expected: {expected}")
                for r in results:
                    print(f"       got: {r.score:.3f} {r.path}")
    finally:
        await embedder.aclose()
        await store.aclose()

    n = len(entries)
    print()
    print(f"questions={n} k={k}")
    print(f"hit@{k}     = {hits}/{n} = {hits / n:.2f}")
    print(f"recall@{k}  = {recall_sum / n:.2f}")
    print(f"MRR        = {mrr_sum / n:.2f}")
    return 0 if hits == n else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).resolve().parent / "questions.yaml",
    )
    args = parser.parse_args()
    return asyncio.run(run(args.questions, args.top_k))


if __name__ == "__main__":
    sys.exit(main())
