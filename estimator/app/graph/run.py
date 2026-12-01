"""Run the graph once on a transcript file, against the real Postgres checkpointer.

    LOGFIRE_CONSOLE=true uv run python -m app.graph.run exercises/session-13/sample_transcript_complex.txt \\
        --estimation-id est-complex-001 --out exercises/session-13/trace_complex.txt

Prints one line per node as it finishes (with its duration) and the final estimate. Spans go to
the Logfire console (LOGFIRE_CONSOLE=true) and, with LOGFIRE_TOKEN set, to the Logfire project.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

import logfire
from openai import AsyncOpenAI, OpenAI

from app.agent.tools import make_search_budgets
from app.config import get_settings
from app.db.session import get_engine, get_sessionmaker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.graph.build import build_graph
from app.graph.checkpointer import close_checkpointer, get_checkpointer
from app.graph.nodes import GraphDeps
from app.graph.observability import configure_observability


async def main(transcript_path: str, estimation_id: str, out: str | None) -> None:
    configure_observability()
    settings = get_settings()
    transcript = Path(transcript_path).read_text(encoding="utf-8")
    lines: list[str] = []

    def emit(text: str) -> None:
        print(text)
        lines.append(text)

    checkpointer = await get_checkpointer()
    embedder = OpenAIEmbedder(OpenAI(api_key=settings.OPENAI_API_KEY))
    async with get_sessionmaker()() as session:
        deps = GraphDeps(
            client=AsyncOpenAI(api_key=settings.OPENAI_API_KEY),
            search=make_search_budgets(session, embedder),
            model=settings.GRAPH_MODEL,
            effort=settings.GRAPH_REASONING_EFFORT,
        )
        graph = build_graph(checkpointer, deps)
        config = {"configurable": {"thread_id": estimation_id}}
        emit(f"thread_id={estimation_id} model={settings.GRAPH_MODEL} effort={settings.GRAPH_REASONING_EFFORT}")
        started = last = time.perf_counter()
        with logfire.span("estimation run", estimation_id=estimation_id):
            async for update in graph.astream({"transcript": transcript}, config, stream_mode="updates"):
                now = time.perf_counter()
                for node, payload in update.items():
                    summary = ", ".join(f"{k}={_size(v)}" for k, v in payload.items())
                    emit(f"NODE {node:<26} {now - last:6.1f}s  -> {summary}")
                last = now
        emit(f"TOTAL {time.perf_counter() - started:.1f}s")
        final = (await graph.aget_state(config)).values

    emit(f"STATUS {final['status']}")
    for issue in final.get("errors", []):
        emit(f"  issue: {issue}")
    emit(json.dumps(final["estimate"], indent=2, ensure_ascii=False))
    await close_checkpointer()
    await get_engine().dispose()
    if out:
        Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _size(value) -> str:
    return f"{len(value)} items" if isinstance(value, list) else str(value)[:40]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transcript")
    parser.add_argument("--estimation-id", default=f"est-{uuid4().hex[:8]}")
    parser.add_argument("--out")
    args = parser.parse_args()
    asyncio.run(main(args.transcript, args.estimation_id, args.out))
