"""Run the agent on a transcript file and print/write its trace.

    uv run python -m app.agent.run exercises/session-12/sample_transcript_simple.txt \\
        --model gpt-5-mini --effort minimal --stub
    uv run python -m app.agent.run exercises/session-12/sample_transcript_complex.txt \\
        --model gpt-5 --effort medium --out exercises/session-12/trace_complex.txt
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from openai import AsyncOpenAI, OpenAI

from app.agent.loop import build_registry, format_trace, run_agent
from app.config import get_settings
from app.db.session import get_engine, get_sessionmaker
from app.embedding_pipeline.embedder import OpenAIEmbedder


def _stub_search():
    """Offline safety net: canned budgets from the course material, no database needed."""
    sys.path.insert(0, str(Path(__file__).parents[2] / "exercises" / "session-12"))
    from reference_retrieval import search_budgets_stub

    async def search(query, filters):
        sectors = [filters["sector"]] if filters and filters.get("sector") else None
        return [
            {
                "budget_id": h["budget_id"], "chunk_id": str(h["id"]), "component": h["budget_id"],
                "description": h["content_preview"], "sector": h["sector"], "year": None,
                "estimated_hours": h["estimated_hours"], "relevance_score": 1 - h["distance"],
            }
            for h in search_budgets_stub(query, {"sectors": sectors} if sectors else None)
        ]

    return search


async def main(args: argparse.Namespace) -> None:
    from app.agent.tools import make_search_budgets

    transcript = Path(args.transcript).read_text(encoding="utf-8")
    api_key = get_settings().OPENAI_API_KEY
    client = AsyncOpenAI(api_key=api_key)
    if args.stub:
        result = await run_agent(
            client, transcript, build_registry(_stub_search()), model=args.model,
            effort=args.effort, max_iterations=args.max_iterations,
        )
    else:
        embedder = OpenAIEmbedder(OpenAI(api_key=api_key))
        async with get_sessionmaker()() as session:
            registry = build_registry(make_search_budgets(session, embedder))
            result = await run_agent(
                client, transcript, registry, model=args.model, effort=args.effort,
                max_iterations=args.max_iterations,
            )
        await get_engine().dispose()

    trace = format_trace(result)
    print(trace)
    if args.out:
        Path(args.out).write_text(trace + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transcript")
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--stub", action="store_true", help="use the canned retrieval stub")
    parser.add_argument("--out", help="also write the trace to this file")
    asyncio.run(main(parser.parse_args()))
