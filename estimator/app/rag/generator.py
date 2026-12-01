"""Grounded estimate generation (Responses API, strict structured output) + citation check."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import structlog
from pydantic import ValidationError

from app.config import get_settings
from app.prompts.loader import render_rag_estimation_prompt
from app.rag.citations import CitationReport, DanglingCitationError, log_report, verify_citations
from app.rag.context import ContextChunk, build_context_block
from app.rag.schemas import Estimate
from app.retrieval.pipeline import Mode, retrieve

log = structlog.get_logger()


class GenerationError(Exception):
    """The model refused or returned nothing parseable."""


@dataclass
class GroundedEstimate:
    estimate: Estimate
    report: CitationReport
    chunks: list[ContextChunk]
    retried: bool

    def raise_for_dangling(self) -> None:
        """Reject the estimate if any line cites a source that was never in the context."""
        if not self.report.passed:
            raise DanglingCitationError(
                f"{self.report.dangling} line(s) cite sources outside the retrieved context"
            )


def generate_estimate(
    client,
    description: str,
    chunks: list[ContextChunk],
    *,
    feedback: str | None = None,
) -> Estimate:
    """One generation call. ``client`` is an ``openai.OpenAI``; raises on refusal or bad schema."""
    system, user = render_rag_estimation_prompt(
        description=description, context_block=build_context_block(chunks), feedback=feedback
    )
    response = client.responses.parse(
        model=get_settings().GENERATION_MODEL,
        input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        text_format=Estimate,
    )
    if response.output_parsed is None:
        raise GenerationError("The model returned no parseable estimate (refusal or truncation)")
    return response.output_parsed


async def estimate_with_verified_citations(
    session,
    embedder,
    client,
    description: str,
    *,
    mode: Mode | None = None,
    rerank: bool | None = None,
    request_id: str | None = None,
) -> GroundedEstimate:
    """Retrieve, generate, verify citations; one corrective retry, never a silent repair.

    If the retry still leaves dangling citations the result is returned with a failing report
    (and logged at error level); callers that must reject it use ``raise_for_dangling()``.
    """
    request_id = request_id or str(uuid4())
    with structlog.contextvars.bound_contextvars(request_id=request_id):
        result = await retrieve(
            session, embedder, description, mode=mode, rerank=rerank,
            top_k=get_settings().GENERATION_TOP_K,
        )
        chunks = [ContextChunk.from_candidate(c) for c in result.candidates]
        context = {c.chunk_id: c for c in chunks}
        retrieved_ids = set(context)

        estimate = await _generate_checked(client, description, chunks, feedback=None)
        report = verify_citations(estimate, retrieved_ids, context=context)
        retried = False
        if not report.passed:
            log_report(report)
            bad = sorted({i for v in report.verdicts for i in v.issues})
            feedback = (
                "Your previous response had invalid citations: "
                + "; ".join(bad)
                + ". Cite only chunk_id/document_id pairs that appear in the <sources> block, "
                "or mark the line as not grounded."
            )
            retried = True
            estimate = await _generate_checked(client, description, chunks, feedback=feedback)
            report = verify_citations(estimate, retrieved_ids, context=context)
        log_report(report)
        return GroundedEstimate(estimate=estimate, report=report, chunks=chunks, retried=retried)


async def _generate_checked(client, description, chunks, *, feedback) -> Estimate:
    """Generate in a thread (sync client); a schema-integrity failure gets one retry."""
    import asyncio

    try:
        return await asyncio.to_thread(generate_estimate, client, description, chunks, feedback=feedback)
    except ValidationError as exc:
        log.warning("estimate_integrity_violation", error=str(exc)[:400])
        hint = "Fix this: " + "; ".join(e["msg"] for e in exc.errors())
        return await asyncio.to_thread(
            generate_estimate, client, description, chunks, feedback=hint
        )
