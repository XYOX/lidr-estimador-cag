"""Result and trace models of the estimation agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

StopReason = Literal["completed", "max_iterations", "no_output"]


class ComponentEstimate(BaseModel):
    name: str
    estimated_hours: float
    reference_budget_ids: list[str]
    unbudgeted: bool  # True when no historical reference was found for this component
    rationale: str


class AgentEstimate(BaseModel):
    summary: str
    components: list[ComponentEstimate]
    total_hours: float
    confidence: Literal["high", "medium", "low"]
    assumptions: list[str]


# Strict JSON Schema for the final answer (text.format). Hand-written on purpose: strict mode needs
# every property required and additionalProperties=false, and the schema is small.
ESTIMATE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "components", "total_hours", "confidence", "assumptions"],
    "properties": {
        "summary": {"type": "string"},
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "name", "estimated_hours", "reference_budget_ids", "unbudgeted", "rationale"
                ],
                "properties": {
                    "name": {"type": "string"},
                    "estimated_hours": {"type": "number"},
                    "reference_budget_ids": {"type": "array", "items": {"type": "string"}},
                    "unbudgeted": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
            },
        },
        "total_hours": {"type": "number"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
}


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any]
    observation: str  # short human-readable summary of the tool result
    is_error: bool = False


class TraceStep(BaseModel):
    """One model turn: what it reasoned, what it did, what came back."""

    number: int
    reasoning: str  # reasoning summary emitted by the model, or "" if none
    calls: list[ToolCallRecord] = Field(default_factory=list)


class AgentResult(BaseModel):
    estimate: AgentEstimate | None
    trace: list[TraceStep]
    stop_reason: StopReason
    warnings: list[str] = Field(default_factory=list)
    iterations: int
