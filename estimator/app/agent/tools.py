"""Agent tools: flat strict schemas for the Responses API + their implementations.

``search_budgets`` wraps the Session 9-10 retrieval pipeline (hybrid + rerank) and is not a
reimplementation of it. ``calculate_estimate`` is deterministic Python: no LLM call.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.retrieval.pipeline import retrieve

# Flat contingency buffer added to every component's central estimate. Transparent: no hidden
# multipliers, and it is reported in the tool result.
CONTINGENCY_FACTOR = 0.15
SEARCH_RESULT_LIMIT = 5
# Filters are applied after retrieval, so retrieve wider than the final cut.
FILTERED_RECALL = 30

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_budgets",
        "description": (
            "Search the company's historical software budgets for work similar to ONE component "
            "or requirement. Call it once per component, never with the whole project. The query "
            "must describe the component in English (the budget archive is written in English), "
            "e.g. 'real-time order and route management backend with REST API', not a transcript "
            "excerpt. Returns up to 5 historical budget components, each with the engineering "
            "hours it actually cost (estimated_hours) and its budget_id, sorted by relevance. "
            "Results can be only loosely related: judge whether each one really matches before "
            "using its hours. An empty list means nothing comparable exists; in that case try one "
            "differently worded query, and if still empty, report the component as unbudgeted "
            "instead of guessing a number. Do not narrow with filters by default: precedents for "
            "a mobile app, an ERP integration or an analytics dashboard exist in every sector, and "
            "a sector filter can hide the best match. Pass filters=null first; use filters only "
            "to exclude clearly irrelevant results."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["query", "filters"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "English description of one component to find precedents for.",
                },
                "filters": {
                    "type": ["object", "null"],
                    "description": "Optional narrowing that EXCLUDES results outside it. Pass null (the default choice) to search the whole archive.",
                    "additionalProperties": False,
                    "required": ["sector", "year_from", "year_to"],
                    "properties": {
                        "sector": {
                            "type": ["string", "null"],
                            "description": "Client sector, lowercase, e.g. 'logistics'. Null = any.",
                        },
                        "year_from": {
                            "type": ["integer", "null"],
                            "description": "Earliest budget year to include. Null = no lower bound.",
                        },
                        "year_to": {
                            "type": ["integer", "null"],
                            "description": "Latest budget year to include. Null = no upper bound.",
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "name": "calculate_estimate",
        "description": (
            "Compute the engineering-hours estimate for a set of components from the historical "
            "hours found for them. Use it after searching, passing every component with the "
            "estimated_hours values of the relevant search results as reference_amounts. Uses the "
            "median of the references plus a 15% contingency per component, and sums the total. "
            "A component with an empty reference_amounts list is costed at 0 and flagged "
            "unbudgeted=true: it is never given an invented number. Pure arithmetic: it does not "
            "search and does not judge relevance, so only pass hours you consider comparable. "
            "Call it once with all components when the searches are done, or earlier for a "
            "partial estimate."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["components"],
            "properties": {
                "components": {
                    "type": "array",
                    "description": "One entry per component to cost.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "reference_amounts"],
                        "properties": {
                            "name": {"type": "string", "description": "Component name."},
                            "reference_amounts": {
                                "type": "array",
                                "description": "Historical hours of comparable components. "
                                "Empty if none was found.",
                                "items": {"type": "number"},
                            },
                        },
                    },
                }
            },
        },
    },
]


def calculate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Cost each component from its historical reference hours, then total.

    The median is the central estimate because it is robust to one outlier budget; the flat
    contingency is applied on top. No references means cost 0 and ``unbudgeted=True``.
    """
    breakdown: list[dict[str, Any]] = []
    for component in args["components"]:
        refs = component["reference_amounts"]
        if refs:
            hours = round(statistics.median(refs) * (1 + CONTINGENCY_FACTOR), 1)
        else:
            hours = 0.0
        breakdown.append(
            {
                "name": component["name"],
                "reference_count": len(refs),
                "estimated_hours": hours,
                "unbudgeted": not refs,
            }
        )
    total = round(sum(item["estimated_hours"] for item in breakdown), 1)
    unbudgeted = [item["name"] for item in breakdown if item["unbudgeted"]]
    summary = f"total={total}h across {len(breakdown)} components"
    if unbudgeted:
        summary += f"; unbudgeted: {', '.join(unbudgeted)}"
    return {
        "components": breakdown,
        "total_hours": total,
        "contingency_factor": CONTINGENCY_FACTOR,
        "summary": summary,
    }


_COMPONENT_RE = re.compile(r"^Component:\s*(.+)$", re.MULTILINE)
_DESCRIPTION_RE = re.compile(r"^Description:\s*(.+)$", re.MULTILINE)


def _passes_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    sector, year_from, year_to = (filters.get(k) for k in ("sector", "year_from", "year_to"))
    if sector and str(metadata.get("client_sector", "")).lower() != sector.lower():
        return False
    year = metadata.get("year")
    if year_from is not None and (year is None or year < year_from):
        return False
    return not (year_to is not None and (year is None or year > year_to))


SearchFn = Callable[[str, dict[str, Any] | None], Awaitable[list[dict[str, Any]]]]


def make_search_budgets(session: AsyncSession, embedder: OpenAIEmbedder) -> SearchFn:
    """Bind the real retrieval pipeline (hybrid + cross-encoder rerank) to the tool contract."""

    async def search_budgets(query: str, filters: dict[str, Any] | None) -> list[dict[str, Any]]:
        has_filters = bool(filters) and any(v is not None for v in filters.values())
        result = await retrieve(
            session, embedder, query, mode="hybrid", rerank=True,
            top_k=FILTERED_RECALL if has_filters else SEARCH_RESULT_LIMIT,
        )
        items = []
        for candidate in result.candidates:
            meta = candidate.metadata
            if not _passes_filters(meta, filters):
                continue
            name = _COMPONENT_RE.search(candidate.content)
            description = _DESCRIPTION_RE.search(candidate.content)
            items.append(
                {
                    "budget_id": meta["budget_id"],
                    "chunk_id": meta["chunk_id"],
                    "component": name.group(1).strip() if name else meta.get("component_id"),
                    "description": description.group(1).strip() if description else "",
                    "sector": meta.get("client_sector"),
                    "year": meta.get("year"),
                    "estimated_hours": meta.get("estimated_hours"),
                    "relevance_score": round(candidate.score, 3) if candidate.score is not None else None,
                }
            )
        return items[:SEARCH_RESULT_LIMIT]

    return search_budgets
