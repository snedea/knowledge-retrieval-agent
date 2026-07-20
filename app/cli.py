from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from app.config import get_settings
from app.services import facts_service, query_service, stats_service


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Knowledge Retrieval Agent: index a doc corpus, then query it.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index the corpus (incremental by default)")
    p_index.add_argument(
        "--full", action="store_true", help="Re-embed everything, ignore the manifest"
    )
    p_index.add_argument(
        "--corpus-root", type=Path, default=None, help="Override CORPUS_ROOT for this run"
    )

    p_query = sub.add_parser("query", help="Ask a question against the index")
    p_query.add_argument("question")
    p_query.add_argument("--top-k", type=int, default=None)

    p_facts = sub.add_parser("facts", help="Hallmark: manage SME-verified facts")
    facts_sub = p_facts.add_subparsers(dest="facts_command", required=True)
    f_add = facts_sub.add_parser("add", help="Add a fact (draft unless --golden)")
    f_add.add_argument("statement")
    f_add.add_argument("--sme", required=True)
    f_add.add_argument("--topics", default="")
    f_add.add_argument("--source", default="")
    f_add.add_argument("--golden", action="store_true", help="Hallmark immediately")
    f_mark = facts_sub.add_parser("hallmark", help="Stamp a draft fact as golden")
    f_mark.add_argument("fact_id", type=int)
    f_mark.add_argument("--sme", required=True)
    f_retire = facts_sub.add_parser("retire", help="Retire a fact (removed from answers)")
    f_retire.add_argument("fact_id", type=int)
    f_list = facts_sub.add_parser("list", help="List facts")
    f_list.add_argument("--status", choices=["draft", "golden", "retired"], default=None)

    p_questions = sub.add_parser("questions", help="Hallmark assay queue")
    questions_sub = p_questions.add_subparsers(dest="questions_command", required=True)
    q_list = questions_sub.add_parser("list", help="List queued questions")
    q_list.add_argument("--status", choices=["open", "answered"], default=None)
    q_answer = questions_sub.add_parser(
        "answer", help="SME answers a queued question; becomes a golden fact"
    )
    q_answer.add_argument("question_id", type=int)
    q_answer.add_argument("answer")
    q_answer.add_argument("--sme", required=True)

    p_stats = sub.add_parser("stats", help="What the agent knows (read-only)")
    p_stats.add_argument(
        "--coverage",
        action="store_true",
        help="Also walk the whole corpus to report what is NOT indexed (slower)",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = get_settings()
    try:
        if args.command == "index":
            if args.corpus_root is not None:
                settings = settings.model_copy(update={"corpus_root": args.corpus_root})
            report = asyncio.run(query_service.run_index(settings, full=args.full))
            print(
                f"indexed={report.indexed_files} skipped={report.skipped_files} "
                f"purged={report.purged_files} chunks={report.chunks_embedded} "
                f"failed={report.failed_files}"
            )
        elif args.command == "query":
            result = asyncio.run(
                query_service.run_query(args.question, settings, top_k=args.top_k)
            )
            print(result.answer)
            print()
            if result.refused:
                routed = result.routed_to or "(no SME registered)"
                print(f"(refused; escalated to {routed}, assay-queue #{result.question_id})")
            else:
                print(f"Grounding: {result.grounding}")
                print("Citations:")
                for c in result.citations:
                    print(f"  [{c.ref}] {c.source} (score {c.score:.3f})")
            print("Retrieved:")
            for r in result.retrieved:
                print(f"  {r.score:.3f} {r.source}")
        elif args.command == "facts":
            if args.facts_command == "add":
                fact = asyncio.run(
                    facts_service.add_fact(
                        args.statement,
                        args.sme,
                        settings,
                        topics=args.topics,
                        source=args.source,
                        golden=args.golden,
                    )
                )
                print(f"fact #{fact.id} [{fact.status}] by {fact.created_by}")
            elif args.facts_command == "hallmark":
                fact = asyncio.run(
                    facts_service.hallmark_fact(args.fact_id, args.sme, settings)
                )
                print(f"fact #{fact.id} is now GOLDEN (hallmarked by {fact.verified_by})")
            elif args.facts_command == "retire":
                fact = asyncio.run(facts_service.retire_fact(args.fact_id, settings))
                print(f"fact #{fact.id} retired")
            elif args.facts_command == "list":
                for fact in facts_service.list_facts(settings, args.status):
                    stamp = f" by {fact.verified_by}" if fact.verified_by else ""
                    first_line = fact.statement.splitlines()[0]
                    print(f"#{fact.id} [{fact.status}{stamp}] {first_line}")
        elif args.command == "questions":
            if args.questions_command == "list":
                for q in facts_service.list_questions(settings, args.status):
                    routed = q.routed_to or "(unassigned)"
                    print(f"#{q.id} [{q.status}] -> {routed}: {q.question}")
            elif args.questions_command == "answer":
                fact, retired = asyncio.run(
                    facts_service.answer_question(
                        args.question_id, args.sme, args.answer, settings
                    )
                )
                print(
                    f"answered; golden fact #{fact.id} created "
                    f"(hallmarked by {fact.verified_by})"
                )
                for old in retired:
                    print(f"superseded fact #{old.id} auto-retired")
        elif args.command == "stats":
            stats = asyncio.run(
                stats_service.collect_stats(settings, coverage=args.coverage)
            )
            include = ",".join(stats.include_only) or "(everything)"
            print(f"corpus: {stats.corpus_root}  include_only: {include}")
            print(
                f"models: embed={stats.embed_model} "
                f"generation={stats.generation_model}"
            )
            print(
                f"indexed: {stats.indexed_files} files, "
                f"{stats.indexed_chunks} chunks "
                f"(last indexed: {stats.last_indexed_at or 'never'})"
            )
            doc_pts = "absent" if stats.doc_points is None else stats.doc_points
            fact_pts = "absent" if stats.fact_points is None else stats.fact_points
            print(f"qdrant points: docs={doc_pts} facts={fact_pts}")
            print("projects:")
            for proj in stats.projects:
                print(f"  {proj.chunks:6d} chunks  {proj.files:4d} files  {proj.project}")
            facts_line = ", ".join(
                f"{status}={n}" for status, n in sorted(stats.facts_by_status.items())
            )
            questions_line = ", ".join(
                f"{status}={n}"
                for status, n in sorted(stats.questions_by_status.items())
            )
            print(f"facts: {facts_line or '(none)'}")
            print(f"questions: {questions_line or '(none)'}")
            if stats.coverage:
                cov = stats.coverage
                pct = (
                    100 * (cov.eligible_files - cov.unindexed_files) / cov.eligible_files
                    if cov.eligible_files
                    else 0.0
                )
                print(
                    f"coverage: {cov.eligible_files} eligible files, "
                    f"{cov.unindexed_files} not indexed "
                    f"({pct:.1f}% covered; {cov.unindexed_projects} projects untouched)"
                )
                print("top unindexed projects:")
                for up in cov.top_unindexed:
                    print(f"  {up.files:6d} files  {up.project}")
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
