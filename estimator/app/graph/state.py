"""Shared, typed state of the estimation graph.

Nodes return partial updates. Fields annotated with ``operator.add`` are accumulators: the
reducer concatenates what each node returns instead of overwriting, so growing lists (budget
matches, errors) merge correctly now and when search is parallelised later.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

Category = Literal["backend", "integration", "mobile", "frontend", "data_analytics", "infrastructure", "other"]
Status = Literal["validated", "needs_review"]


class Component(TypedDict):
    name: str
    category: Category
    description: str  # the requirements it groups, joined: the search query context


class BudgetMatch(TypedDict):
    component: str  # component the match was retrieved for
    reference_budget_id: str
    amount: float  # historical engineering hours
    chunk_id: str
    description: str


class EstimationState(TypedDict, total=False):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulator field: grows as each component is searched.
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict[str, Any] | None
    status: Status | None
    # Accumulator field: validation problems found along the flow.
    errors: Annotated[list[str], operator.add]
