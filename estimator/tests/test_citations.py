"""Line-level schema integrity, citation verification and the verify-then-retry flow."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.rag import generator
from app.rag.citations import DanglingCitationError, LineStatus, verify_citations
from app.rag.context import ContextChunk
from app.rag.generator import estimate_with_verified_citations
from app.rag.schemas import Estimate, EstimateLineItem, SourceReference
from app.retrieval.pipeline import Candidate, RetrievalResult

CHUNK = ContextChunk("BUD-1::AUTH-001", "BUD-1", "Description: OAuth login with refresh tokens\nEstimated hours: 220")
CONTEXT = {CHUNK.chunk_id: CHUNK}


def _ref(chunk_id="BUD-1::AUTH-001", document_id="BUD-1", evidence="Estimated hours: 220"):
    return SourceReference(chunk_id=chunk_id, document_id=document_id, evidence=evidence)


def _line(component="auth", hours=220.0, sources=None, grounded=True):
    return EstimateLineItem(
        component=component, hours=hours, rationale="r", grounded=grounded,
        sources=[_ref()] if sources is None else sources,
    )


def _estimate(*lines) -> Estimate:
    return Estimate(summary="s", lines=list(lines), confidence="medium")


def test_grounded_line_without_sources_is_rejected() -> None:
    with pytest.raises(ValidationError, match="cites no source"):
        _line(sources=[])


def test_ungrounded_line_cannot_carry_hours_or_sources() -> None:
    with pytest.raises(ValidationError):
        _line(grounded=False, hours=40.0, sources=[])
    with pytest.raises(ValidationError):
        _line(grounded=False, hours=0.0, sources=[_ref()])
    assert _line(grounded=False, hours=0.0, sources=[]).hours == 0


def test_total_hours_is_derived_from_lines() -> None:
    assert _estimate(_line(hours=100.0), _line(hours=50.0)).total_hours == 150.0


def test_verified_line_is_grounded() -> None:
    report = verify_citations(_estimate(_line()), {"BUD-1::AUTH-001"}, context=CONTEXT)
    assert [v.status for v in report.verdicts] == [LineStatus.GROUNDED]
    assert report.passed and report.verdicts[0].unverified_evidence == []


def test_dangling_citation_planted_on_purpose_is_detected() -> None:
    planted = _line(component="payments", sources=[_ref(chunk_id="BUD-9::PAY-999", document_id="BUD-9")])
    report = verify_citations(_estimate(_line(), planted), {"BUD-1::AUTH-001"})
    assert [v.status for v in report.verdicts] == [LineStatus.GROUNDED, LineStatus.DANGLING]
    assert report.dangling == 1 and not report.passed
    assert "BUD-9::PAY-999" in report.verdicts[1].issues[0]


def test_one_bad_source_among_good_ones_makes_the_line_dangling() -> None:
    line = _line(sources=[_ref(), _ref(chunk_id="BUD-1::GHOST", document_id="BUD-1")])
    report = verify_citations(_estimate(line), {"BUD-1::AUTH-001"})
    assert report.verdicts[0].status is LineStatus.DANGLING


def test_ungrounded_lines_are_reported_as_no_data() -> None:
    report = verify_citations(_estimate(_line(grounded=False, hours=0.0, sources=[])), set())
    assert [v.status for v in report.verdicts] == [LineStatus.NO_DATA]
    assert report.passed and report.no_data == 1


def test_real_chunk_with_wrong_document_is_dangling() -> None:
    line = _line(sources=[_ref(document_id="BUD-OTHER")])
    report = verify_citations(_estimate(line), {"BUD-1::AUTH-001"}, context=CONTEXT)
    assert report.verdicts[0].status is LineStatus.DANGLING


def test_non_verbatim_evidence_is_flagged_but_not_dangling() -> None:
    line = _line(sources=[_ref(evidence="roughly two hundred hours")])
    report = verify_citations(_estimate(line), {"BUD-1::AUTH-001"}, context=CONTEXT)
    assert report.verdicts[0].status is LineStatus.GROUNDED
    assert report.verdicts[0].unverified_evidence == ["BUD-1::AUTH-001"]


# ---- orchestration ---------------------------------------------------------


class FakeResponses:
    def __init__(self, outputs: list) -> None:
        self.outputs = list(outputs)
        self.feedbacks: list[str] = []

    def parse(self, *, model, input, text_format):
        self.feedbacks.append(input[1]["content"])
        return SimpleNamespace(output_parsed=self.outputs.pop(0))


def _patch_retrieve(monkeypatch) -> None:
    async def fake_retrieve(session, embedder, query, **kw):
        cand = Candidate(
            chunk_id=1, document_id=1, chunk_type="budget_component", content=CHUNK.text,
            metadata={"chunk_id": CHUNK.chunk_id, "budget_id": CHUNK.document_id},
        )
        return RetrievalResult(candidates=[cand])

    monkeypatch.setattr(generator, "retrieve", fake_retrieve)


async def test_dangling_citation_triggers_one_corrective_retry(monkeypatch) -> None:
    _patch_retrieve(monkeypatch)
    bad = _estimate(_line(sources=[_ref(chunk_id="BUD-9::GHOST", document_id="BUD-9")]))
    client = SimpleNamespace(responses=FakeResponses([bad, _estimate(_line())]))

    outcome = await estimate_with_verified_citations(None, None, client, "desc", request_id="r1")

    assert outcome.retried and outcome.report.passed
    assert "BUD-9::GHOST" in client.responses.feedbacks[1]  # the retry names the invalid id
    outcome.raise_for_dangling()


async def test_unrepaired_dangling_is_reported_and_can_be_rejected(monkeypatch) -> None:
    _patch_retrieve(monkeypatch)
    bad = _estimate(_line(sources=[_ref(chunk_id="BUD-9::GHOST", document_id="BUD-9")]))
    client = SimpleNamespace(responses=FakeResponses([bad, bad]))

    outcome = await estimate_with_verified_citations(None, None, client, "desc")

    assert not outcome.report.passed
    with pytest.raises(DanglingCitationError):
        outcome.raise_for_dangling()


async def test_clean_estimate_makes_a_single_call(monkeypatch) -> None:
    _patch_retrieve(monkeypatch)
    client = SimpleNamespace(responses=FakeResponses([_estimate(_line())]))
    outcome = await estimate_with_verified_citations(None, None, client, "desc")
    assert not outcome.retried and len(client.responses.feedbacks) == 1
