"""Output schema of the grounded estimate: every line carries the sources it derives from.

The integrity rule lives in a validator, not in the JSON schema sent to the model, so the
Responses API strict schema stays simple while an invalid response still fails parsing.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator

Confidence = Literal["high", "medium", "low", "insufficient"]


class SourceReference(BaseModel):
    chunk_id: str  # traceable id of the retrieved chunk, "{budget_id}::{component_id}"
    document_id: str  # historical budget the chunk belongs to
    evidence: str  # verbatim span or figure from the source backing the line


class EstimateLineItem(BaseModel):
    component: str
    hours: float
    rationale: str
    grounded: bool  # False => no sufficient source data
    sources: list[SourceReference]  # non-empty iff grounded is True

    @model_validator(mode="after")
    def _enforce_grounding_integrity(self) -> EstimateLineItem:
        if self.grounded and not self.sources:
            raise ValueError(f"line '{self.component}' is grounded but cites no source")
        if not self.grounded and (self.sources or self.hours != 0):
            raise ValueError(
                f"line '{self.component}' is not grounded: it must have 0 hours and no sources"
            )
        return self


class Estimate(BaseModel):
    summary: str
    lines: list[EstimateLineItem]
    confidence: Confidence

    @property
    def total_hours(self) -> float:
        # Derived, never generated: a model-written total can disagree with its own lines.
        return sum(line.hours for line in self.lines)
