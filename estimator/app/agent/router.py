"""POST /api/v1/estimate/agent: the business backend sends a transcript, gets the estimate.

The loop is invisible to the caller, as with the fixed pipeline; the trace is returned next to
the estimate so a client can show or store how the agent got there.

Error mapping: a run that does not end in a valid estimate (iteration cap hit, malformed final
answer) is HTTP 502 carrying the trace, so the failure is debuggable; a null estimate is never
returned with a 200.
"""

from __future__ import annotations

from functools import lru_cache

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import ToolImpl, build_registry, run_agent
from app.agent.schemas import AgentResult
from app.agent.tools import make_search_budgets
from app.config import get_settings
from app.db.session import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.router import get_embedder

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["agent"])


class AgentEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)


@lru_cache
def get_agent_client() -> AsyncOpenAI:
    api_key = get_settings().OPENAI_API_KEY
    if not api_key:
        log.error("agent_unavailable", reason="OPENAI_API_KEY is not set")
        raise HTTPException(status_code=500, detail="Agent service is not available")
    return AsyncOpenAI(api_key=api_key)


def get_tool_registry(
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> dict[str, ToolImpl]:
    return build_registry(make_search_budgets(session, embedder))


@router.post("/estimate/agent", response_model=AgentResult)
async def estimate_with_agent(
    request: AgentEstimateRequest,
    client: AsyncOpenAI = Depends(get_agent_client),
    registry: dict[str, ToolImpl] = Depends(get_tool_registry),
):
    settings = get_settings()
    try:
        result = await run_agent(
            client, request.transcript, registry,
            model=settings.AGENT_MODEL,
            effort=settings.AGENT_REASONING_EFFORT,
            max_iterations=settings.AGENT_MAX_ITERATIONS,
        )
    except OpenAIError as exc:
        log.error("agent_upstream_failed", error_type=type(exc).__name__, error=str(exc)[:400])
        raise HTTPException(status_code=502, detail="Agent model call failed") from exc

    if result.estimate is None:
        return JSONResponse(status_code=502, content=result.model_dump(mode="json"))
    return result
