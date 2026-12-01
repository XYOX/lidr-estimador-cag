"""Post-generation citation verification.

A cited ``chunk_id`` that was never in the context handed to the LLM is not a citation, it is a
hallucination that looks rigorous. This module flags every such line.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum

import structlog
from pydantic import BaseModel, Field

from app.rag.context import ContextChunk
from app.rag.schemas import Estimate

log = structlog.get_logger()


class LineStatus(str, Enum):
    GROUNDED = "grounded"  # grounded=True and every cited source exists in the context
    DANGLING = "dangling"  # cites a chunk that was never retrieved (or mislabels its document)
    NO_DATA = "no_data"  # grounded=False: explicitly marked as insufficient data


class LineVerdict(BaseModel):
    component: str
    status: LineStatus
    issues: list[str] = Field(default_factory=list)  # why a line is dangling
    unverified_evidence: list[str] = Field(default_factory=list)  # chunk ids, evidence not verbatim


class CitationReport(BaseModel):
    verdicts: list[LineVerdict]

    def _count(self, status: LineStatus) -> int:
        return sum(1 for v in self.verdicts if v.status is status)

    @property
    def grounded(self) -> int:
        return self._count(LineStatus.GROUNDED)

    @property
    def dangling(self) -> int:
        return self._count(LineStatus.DANGLING)

    @property
    def no_data(self) -> int:
        return self._count(LineStatus.NO_DATA)

    @property
    def passed(self) -> bool:
        return self.dangling == 0


class DanglingCitationError(Exception):
    """Raised by callers that must reject an estimate with dangling citations."""


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_citations(
    estimate: Estimate,
    retrieved_chunk_ids: set[str],
    *,
    context: Mapping[str, ContextChunk] | None = None,
) -> CitationReport:
    """Flag any line whose cited chunk_id was never in the retrieved context.

    With ``context`` (chunk_id -> chunk) two extra checks run: the cited ``document_id`` must be
    the one the chunk belongs to (otherwise the line is dangling), and ``evidence`` should appear
    verbatim in the chunk text (otherwise it is only listed in ``unverified_evidence``, because
    paraphrased evidence is a weaker failure than an invented source).
    """
    verdicts: list[LineVerdict] = []
    for line in estimate.lines:
        if not line.grounded:
            verdicts.append(LineVerdict(component=line.component, status=LineStatus.NO_DATA))
            continue

        issues: list[str] = []
        unverified: list[str] = []
        for source in line.sources:
            if source.chunk_id not in retrieved_chunk_ids:
                issues.append(f"chunk_id '{source.chunk_id}' was not in the retrieved context")
                continue
            chunk = context.get(source.chunk_id) if context else None
            if chunk is None:
                continue
            if source.document_id != chunk.document_id:
                issues.append(
                    f"chunk_id '{source.chunk_id}' belongs to '{chunk.document_id}', "
                    f"not '{source.document_id}'"
                )
            if _normalise(source.evidence) not in _normalise(chunk.text):
                unverified.append(source.chunk_id)
        status = LineStatus.DANGLING if issues else LineStatus.GROUNDED
        verdicts.append(
            LineVerdict(
                component=line.component, status=status, issues=issues, unverified_evidence=unverified
            )
        )
    return CitationReport(verdicts=verdicts)


def log_report(report: CitationReport) -> None:
    """Log the outcome (``request_id`` comes from the bound structlog contextvars).

    A dangling citation is a quality failure, so it is logged at error level, per line.
    """
    for verdict in report.verdicts:
        if verdict.status is LineStatus.DANGLING:
            log.error("dangling_citation", component=verdict.component, issues=verdict.issues)
    emit = log.info if report.passed else log.error
    emit(
        "citation_verification",
        lines=len(report.verdicts),
        grounded=report.grounded,
        dangling=report.dangling,
        no_data=report.no_data,
        passed=report.passed,
    )
