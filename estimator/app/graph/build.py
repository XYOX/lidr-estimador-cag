"""Wiring of the estimation graph.

START -> extract_requirements -> classify_components -> search_budgets -> generate_estimate
      -> validate_and_consolidate -+-> finalize_validated ---> END      (no issues)
                                   +-> finalize_needs_review -> END      (any issue)
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import GraphDeps, make_nodes
from app.graph.state import EstimationState


def route_after_validation(state: EstimationState) -> str:
    """First conditional edge: a failed validation goes to human review, never silently to END."""
    return "needs_review" if state.get("errors") else "validated"


async def finalize_validated(state: EstimationState) -> dict[str, Any]:
    return {"status": "validated"}


async def finalize_needs_review(state: EstimationState) -> dict[str, Any]:
    return {"status": "needs_review"}


def build_graph(checkpointer: Any, deps: GraphDeps):
    nodes = make_nodes(deps)
    builder = StateGraph(EstimationState)
    for name, node in nodes.items():
        builder.add_node(name, node)
    builder.add_node("finalize_validated", finalize_validated)
    builder.add_node("finalize_needs_review", finalize_needs_review)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    builder.add_edge("classify_components", "search_budgets")  # sequential for now
    builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")
    builder.add_conditional_edges(
        "validate_and_consolidate",
        route_after_validation,
        {"validated": "finalize_validated", "needs_review": "finalize_needs_review"},
    )
    builder.add_edge("finalize_validated", END)
    builder.add_edge("finalize_needs_review", END)
    return builder.compile(checkpointer=checkpointer)
