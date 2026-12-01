"""The five nodes of the estimation graph, as functions of the state.

Each node reads the shared state and returns a PARTIAL update; the graph merges it (with the
reducers declared in ``state.py``). External dependencies (LLM client, retrieval) are bound once
by ``make_nodes`` so the node bodies stay free of globals and easy to test.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import logfire
import structlog
from pydantic import BaseModel, ValidationError

from app.agent.schemas import AgentEstimate
from app.agent.tools import calculate_estimate
from app.graph.schemas import ClassifiedComponents, EstimateDraft, ExtractedRequirements
from app.graph.state import BudgetMatch, Component, EstimationState
from app.prompts.loader import render_graph_prompt

log = structlog.get_logger()

TOTAL_TOLERANCE_HOURS = 0.5
VALID_CONFIDENCE = {"high", "medium", "low"}

SearchFn = Callable[[str, dict[str, Any] | None], Awaitable[list[dict[str, Any]]]]


@dataclass
class GraphDeps:
    client: Any  # openai.AsyncOpenAI
    search: SearchFn  # search_budgets backend (the S9-S10 retrieval, via app.agent.tools)
    model: str
    effort: str


async def _parse(deps: GraphDeps, prompt_name: str, user: str, output: type[BaseModel]) -> Any:
    """One structured-output call; the parsed model, or an error if the model returned nothing."""
    response = await deps.client.responses.parse(
        model=deps.model,
        input=[
            {"role": "system", "content": render_graph_prompt(prompt_name)},
            {"role": "user", "content": user},
        ],
        text_format=output,
        reasoning={"effort": deps.effort},
    )
    if response.output_parsed is None:
        raise RuntimeError(f"model returned no parseable output for '{prompt_name}'")
    return response.output_parsed


def make_nodes(deps: GraphDeps) -> dict[str, Callable[[EstimationState], Awaitable[dict[str, Any]]]]:
    async def extract_requirements(state: EstimationState) -> dict[str, Any]:
        with logfire.span("node: extract_requirements"):
            parsed = await _parse(
                deps, "extract_requirements", state["transcript"], ExtractedRequirements
            )
            logfire.info("requirements extracted", count=len(parsed.requirements))
            return {"requirements": parsed.requirements}

    async def classify_components(state: EstimationState) -> dict[str, Any]:
        with logfire.span("node: classify_components"):
            requirements = state["requirements"]
            numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(requirements))
            parsed = await _parse(deps, "classify_components", numbered, ClassifiedComponents)
            components: list[Component] = [
                {
                    "name": c.name,
                    "category": c.category,
                    "description": " ".join(
                        requirements[i] for i in c.requirement_indexes if 0 <= i < len(requirements)
                    ),
                }
                for c in parsed.components
            ]
            logfire.info("components classified", count=len(components))
            return {"components": components}

    async def search_budgets(state: EstimationState) -> dict[str, Any]:
        # Sequential on purpose for now: one component after the other.
        with logfire.span("node: search_budgets"):
            matches: list[BudgetMatch] = []
            for component in state["components"]:
                with logfire.span("search component", component=component["name"]):
                    query = f"{component['name']}: {component['description']}"
                    items = await deps.search(query, None)
                    logfire.info("budgets found", component=component["name"], count=len(items))
                    matches.extend(
                        {
                            "component": component["name"],
                            "reference_budget_id": item["budget_id"],
                            "amount": float(item["estimated_hours"]),
                            "chunk_id": item["chunk_id"],
                            "description": item["description"],
                        }
                        for item in items
                    )
            # Partial update: the reducer appends it to the accumulator field.
            return {"budget_matches": matches}

    async def generate_estimate(state: EstimationState) -> dict[str, Any]:
        with logfire.span("node: generate_estimate"):
            candidates = [
                {
                    "component": c["name"],
                    "description": c["description"],
                    "candidates": [
                        {k: m[k] for k in ("chunk_id", "reference_budget_id", "amount", "description")}
                        for m in state["budget_matches"]
                        if m["component"] == c["name"]
                    ],
                }
                for c in state["components"]
            ]
            draft = await _parse(
                deps, "generate_estimate", json.dumps(candidates, ensure_ascii=False), EstimateDraft
            )
            return {"estimate": _consolidate(state, draft)}

    async def validate_and_consolidate(state: EstimationState) -> dict[str, Any]:
        with logfire.span("node: validate_and_consolidate"):
            issues = _validation_issues(state)
            for issue in issues:
                log.warning("estimate_validation_issue", issue=issue)
            logfire.info("validation done", issues=len(issues))
            return {"errors": issues}

    return {
        "extract_requirements": extract_requirements,
        "classify_components": classify_components,
        "search_budgets": search_budgets,
        "generate_estimate": generate_estimate,
        "validate_and_consolidate": validate_and_consolidate,
    }


def _consolidate(state: EstimationState, draft: EstimateDraft) -> dict[str, Any]:
    """Turn the model's reference selection into an estimate; the hours are computed, not generated."""
    selection_by_name = {s.component: s for s in draft.selections}
    to_cost = []
    meta: dict[str, dict[str, Any]] = {}
    for component in state["components"]:
        name = component["name"]
        selection = selection_by_name.get(name)
        wanted = set(selection.reference_chunk_ids) if selection else set()
        # Only matches retrieved for THIS component can be cited: an invented id is dropped.
        chosen = [m for m in state["budget_matches"] if m["component"] == name and m["chunk_id"] in wanted]
        to_cost.append({"name": name, "reference_amounts": [m["amount"] for m in chosen]})
        meta[name] = {
            "budget_ids": sorted({m["reference_budget_id"] for m in chosen}),
            "rationale": selection.rationale if selection else "No selection was made for this component.",
        }
    costed = calculate_estimate({"components": to_cost})
    estimate = AgentEstimate(
        summary=draft.summary,
        components=[
            {
                "name": item["name"],
                "estimated_hours": item["estimated_hours"],
                "reference_budget_ids": meta[item["name"]]["budget_ids"],
                "unbudgeted": item["unbudgeted"],
                "rationale": meta[item["name"]]["rationale"],
            }
            for item in costed["components"]
        ],
        total_hours=costed["total_hours"],
        confidence=draft.confidence if draft.confidence in VALID_CONFIDENCE else "low",
        assumptions=draft.assumptions,
    )
    return estimate.model_dump()


def _validation_issues(state: EstimationState) -> list[str]:
    """Deterministic review of the estimate. Any issue sends the run to human review."""
    raw = state.get("estimate")
    if not raw:
        return ["no estimate was generated"]
    try:
        estimate = AgentEstimate.model_validate(raw)
    except ValidationError as exc:
        return [f"estimate does not match the schema: {str(exc)[:200]}"]

    issues: list[str] = []
    known_budgets = {m["reference_budget_id"] for m in state.get("budget_matches", [])}
    expected = {c["name"] for c in state.get("components", [])}
    if {c.name for c in estimate.components} != expected:
        issues.append("estimate components do not match the classified components")
    parts = sum(c.estimated_hours for c in estimate.components)
    if abs(parts - estimate.total_hours) > TOTAL_TOLERANCE_HOURS:
        issues.append(f"components sum to {parts:g}h but total_hours is {estimate.total_hours:g}")
    for c in estimate.components:
        if c.unbudgeted:
            issues.append(f"'{c.name}' has no comparable historical precedent (unbudgeted)")
        elif not c.reference_budget_ids or c.estimated_hours <= 0:
            issues.append(f"'{c.name}' is budgeted but has no references or no hours")
        unknown = set(c.reference_budget_ids) - known_budgets
        if unknown:
            issues.append(f"'{c.name}' cites budgets that were never retrieved: {sorted(unknown)}")
    if estimate.total_hours <= 0:
        issues.append("total_hours is zero")
    return issues
