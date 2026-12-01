"""Structured outputs requested from the model by the LLM nodes."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.graph.state import Category


class ExtractedRequirements(BaseModel):
    requirements: list[str] = Field(description="Self-contained requirements, in English.")


class ClassifiedComponent(BaseModel):
    name: str = Field(description="Short English name of the component.")
    category: Category
    requirement_indexes: list[int] = Field(description="Indexes of the requirements it groups.")


class ClassifiedComponents(BaseModel):
    components: list[ClassifiedComponent]


class ComponentSelection(BaseModel):
    component: str
    # chunk_ids of the matches judged truly comparable; empty means no valid precedent.
    reference_chunk_ids: list[str]
    rationale: str


class EstimateDraft(BaseModel):
    summary: str
    selections: list[ComponentSelection]
    confidence: str = Field(description="One of: high, medium, low.")
    assumptions: list[str]
