"""POST /api/v1/estimate/graph: same contract as before (transcript in, estimate + status out).

The business backend does not see the graph. ``estimation_id`` (generated when omitted) is the
LangGraph ``thread_id``: every checkpoint of the run is stored under it.
"""

from __future__ import annotations

from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.router import get_agent_client
from app.agent.schemas import AgentEstimate
from app.agent.tools import make_search_budgets
from app.config import get_settings
from app.db.session import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.router import get_embedder
from app.graph.build import build_graph
from app.graph.checkpointer import get_checkpointer
from app.graph.nodes import GraphDeps, SearchFn

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["graph"])


class GraphEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(default=None, max_length=128)


class GraphEstimateResponse(BaseModel):
    estimation_id: str
    status: str  # "validated" | "needs_review"
    estimate: AgentEstimate
    issues: list[str]  # why the run needs review; empty when validated


def get_search_fn(
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> SearchFn:
    return make_search_budgets(session, embedder)


@router.post("/estimate/graph", response_model=GraphEstimateResponse)
async def estimate_with_graph(
    request: GraphEstimateRequest,
    client: AsyncOpenAI = Depends(get_agent_client),
    search: SearchFn = Depends(get_search_fn),
    checkpointer=Depends(get_checkpointer),
):
    settings = get_settings()
    estimation_id = request.estimation_id or str(uuid4())
    graph = build_graph(
        checkpointer,
        GraphDeps(client=client, search=search, model=settings.GRAPH_MODEL, effort=settings.GRAPH_REASONING_EFFORT),
    )
    config = {"configurable": {"thread_id": estimation_id}}
    try:
        result = await graph.ainvoke({"transcript": request.transcript}, config)
    except Exception as exc:  # noqa: BLE001 - any node failure is an upstream failure for the caller
        log.error("graph_failed", estimation_id=estimation_id, error_type=type(exc).__name__, error=str(exc)[:400])
        raise HTTPException(status_code=502, detail="Estimation graph failed") from exc

    return GraphEstimateResponse(
        estimation_id=estimation_id,
        status=result["status"],
        estimate=AgentEstimate.model_validate(result["estimate"]),
        issues=result.get("errors", []),
    )
