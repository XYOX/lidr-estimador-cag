"""RAGAS baseline for the grounded generator, over the extended golden set.

    uv run python -m evals.generation.run_ragas --repeats 3 --out evals/generation/results.json

For every golden query: retrieve (hybrid, no rerank), generate the line-cited estimate, verify
its citations, then score faithfulness, answer_relevancy, context_precision and context_recall
with an LLM judge (OPENAI_API_KEY; embeddings: text-embedding-3-small).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import warnings
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.db.session import get_engine, get_sessionmaker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.rag.generator import estimate_with_verified_citations
from app.rag.schemas import Estimate

GOLDEN_PATH = Path(__file__).parents[1] / "retrieval" / "golden_set.json"
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
JUDGE_MODEL = "gpt-4o-mini"


def estimate_to_text(estimate: Estimate) -> str:
    """Plain-text rendering of the estimate: the ``answer`` RAGAS judges."""
    out = [estimate.summary, f"Estimated total: {estimate.total_hours:g} hours."]
    for line in estimate.lines:
        if line.grounded:
            cites = ", ".join(f"{s.chunk_id} ({s.evidence})" for s in line.sources)
            out.append(f"- {line.component}: {line.hours:g} hours. {line.rationale} Sources: {cites}")
        else:
            out.append(f"- {line.component}: insufficient data. {line.rationale}")
    return "\n".join(out)


async def generate_all(golden: list[dict]) -> list[dict]:
    settings = get_settings()
    embedder = OpenAIEmbedder(OpenAI(api_key=settings.OPENAI_API_KEY))
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    rows = []
    async with get_sessionmaker()() as session:
        for item in golden:
            outcome = await estimate_with_verified_citations(
                session, embedder, client, item["query"], mode="hybrid", rerank=False,
                request_id=f"ragas-{item['id']}",
            )
            rows.append(
                {
                    "id": item["id"],
                    "question": item["query"],
                    "answer": estimate_to_text(outcome.estimate),
                    # What the generator actually received (ids included), not the bare chunk text: the answer
                    # and the ground truth cite those ids, so the judge must be able to see them.
                    "contexts": [c.as_source_block() for c in outcome.chunks],
                    "ground_truth": item["ground_truth"],
                    "citations": {
                        "grounded": outcome.report.grounded,
                        "dangling": outcome.report.dangling,
                        "no_data": outcome.report.no_data,
                        "retried": outcome.retried,
                    },
                }
            )
    await get_engine().dispose()
    return rows


def score(rows: list[dict]) -> list[dict]:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    api_key = get_settings().OPENAI_API_KEY
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
                "reference": r["ground_truth"],
            }
            for r in rows
        ]
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, api_key=api_key, temperature=0)),
        embeddings=LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
        ),
        raise_exceptions=False,
    )
    return result.to_pandas().to_dict(orient="records")


def to_markdown(rows: list[dict], scores: list[dict]) -> str:
    lines = [
        "| Query | faithfulness | answer_relevancy | context_precision | context_recall |",
        "|---|---|---|---|---|",
    ]
    for r, s in zip(rows, scores, strict=True):
        lines.append(f"| {r['id']} | " + " | ".join(f"{s[m]:.2f}" for m in METRICS) + " |")
    means = [statistics.mean(s[m] for s in scores) for m in METRICS]
    lines.append("| **mean** | " + " | ".join(f"**{v:.2f}**" for v in means) + " |")
    return "\n".join(lines)


async def main(out: Path | None, repeats: int) -> None:
    golden = json.loads(GOLDEN_PATH.read_text())["queries"]
    runs = []
    for _ in range(repeats):
        rows = await generate_all(golden)
        runs.append((rows, score(rows)))

    # Generation and the LLM judge are both stochastic: report the per-query mean over runs and
    # the spread, so a single lucky or unlucky pass is not mistaken for a trend.
    mean_scores = [
        {m: statistics.mean(scores[i][m] for _, scores in runs) for m in METRICS}
        for i in range(len(golden))
    ]
    print(f"Mean of {repeats} run(s)")
    print(to_markdown(runs[0][0], mean_scores))
    for i, item in enumerate(golden):
        spread = {
            m: max(scores[i][m] for _, scores in runs) - min(scores[i][m] for _, scores in runs)
            for m in METRICS
        }
        cites = [rows[i]["citations"] for rows, _ in runs]
        print(item["id"], "spread", {m: round(v, 2) for m, v in spread.items()})
        print("   citations per run:", cites)
    if out:
        payload = [
            [{**r, "scores": {m: s[m] for m in METRICS}} for r, s in zip(rows, scores, strict=True)]
            for rows, scores in runs
        ]
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write answers, contexts and scores as JSON")
    parser.add_argument("--repeats", type=int, default=3, help="full runs to average")
    args = parser.parse_args()
    asyncio.run(main(args.out, args.repeats))
