"""The agent loop, driven by hand: model decides -> we run the tool -> we feed the result back.

No framework and no server-side agentic chaining: every ``function_call`` the model emits is
executed here, so every step can be captured in the trace.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from pydantic import ValidationError

from app.agent.schemas import (
    ESTIMATE_JSON_SCHEMA,
    AgentEstimate,
    AgentResult,
    StopReason,
    ToolCallRecord,
    TraceStep,
)
from app.agent.tools import TOOLS, calculate_estimate
from app.prompts.loader import render_agent_system_prompt

log = structlog.get_logger()

DEFAULT_MAX_ITERATIONS = 10
TOTAL_TOLERANCE_HOURS = 0.5

ToolImpl = Callable[[dict[str, Any]], Awaitable[Any]]


def build_registry(search_budgets: Callable[..., Awaitable[list[dict[str, Any]]]]) -> dict[str, ToolImpl]:
    """Map tool names to async callables taking the parsed ``arguments`` dict."""

    async def _search(args: dict[str, Any]) -> list[dict[str, Any]]:
        return await search_budgets(args["query"], args.get("filters"))

    async def _calculate(args: dict[str, Any]) -> dict[str, Any]:
        return calculate_estimate(args)

    return {"search_budgets": _search, "calculate_estimate": _calculate}


def _reasoning_text(output: list[Any]) -> str:
    """Join the reasoning summaries the model emitted in this turn (empty if none)."""
    parts = [
        part.text
        for item in output
        if item.type == "reasoning"
        for part in (getattr(item, "summary", None) or [])
    ]
    return "\n".join(parts).strip()


def _final_text(output: list[Any]) -> str:
    return "".join(
        part.text
        for item in output
        if item.type == "message"
        for part in item.content
        if part.type == "output_text"
    )


def _summarize(name: str, result: Any) -> str:
    """One-line observation for the trace; the model still receives the full result."""
    if name == "search_budgets":
        if not result:
            return "0 items"
        items = ", ".join(
            f"{r['budget_id']}/{r['component']} {r['estimated_hours']:g}h" for r in result
        )
        return f"{len(result)} items: {items}"
    if name == "calculate_estimate":
        return result["summary"]
    return str(result)[:200]


async def _run_tool(registry: dict[str, ToolImpl], call: Any) -> tuple[Any, ToolCallRecord]:
    """Execute one function_call. Failures go back to the model as an error result, not a crash."""
    arguments: dict[str, Any] = {}
    try:
        arguments = json.loads(call.arguments)
        if call.name not in registry:
            raise KeyError(f"unknown tool '{call.name}'")
        result = await registry[call.name](arguments)
        return result, ToolCallRecord(
            name=call.name, arguments=arguments, observation=_summarize(call.name, result)
        )
    except Exception as exc:  # noqa: BLE001 - any tool failure must reach the model as data
        log.warning("tool_failed", tool=call.name, error_type=type(exc).__name__, error=str(exc)[:300])
        message = f"{type(exc).__name__}: {exc}"
        return {"error": message}, ToolCallRecord(
            name=call.name, arguments=arguments, observation=f"ERROR {message}", is_error=True
        )


def _check_coherence(estimate: AgentEstimate, calculated_total: float | None) -> list[str]:
    warnings: list[str] = []
    if calculated_total is None:
        warnings.append("calculate_estimate was never called")
    elif abs(estimate.total_hours - calculated_total) > TOTAL_TOLERANCE_HOURS:
        warnings.append(
            f"total_hours {estimate.total_hours:g} differs from calculate_estimate "
            f"total {calculated_total:g}"
        )
    parts = sum(c.estimated_hours for c in estimate.components)
    if abs(parts - estimate.total_hours) > TOTAL_TOLERANCE_HOURS:
        warnings.append(f"components sum to {parts:g}h but total_hours is {estimate.total_hours:g}")
    for component in estimate.components:
        if component.unbudgeted and component.estimated_hours != 0:
            warnings.append(f"'{component.name}' is unbudgeted but has {component.estimated_hours:g}h")
    return warnings


async def run_agent(
    client: Any,
    transcript: str,
    registry: dict[str, ToolImpl],
    *,
    model: str = "gpt-5",
    effort: str = "medium",
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> AgentResult:
    """Run the reason -> act -> observe loop until the model answers or the cap is hit.

    ``client`` is an ``openai.AsyncOpenAI``. Each iteration is one ``responses.create`` call;
    tool results are returned as ``function_call_output`` items carrying the call's ``call_id``,
    chained with ``previous_response_id``.
    """
    common: dict[str, Any] = {
        "model": model,
        "instructions": render_agent_system_prompt(),  # not carried over by previous_response_id
        "tools": TOOLS,
        "reasoning": {"effort": effort, "summary": "auto"},
        "text": {
            "format": {
                "type": "json_schema",
                "name": "estimate",
                "schema": ESTIMATE_JSON_SCHEMA,
                "strict": True,
            }
        },
    }
    trace: list[TraceStep] = []
    next_input: Any = transcript
    previous_response_id: str | None = None
    calculated_total: float | None = None

    for iteration in range(1, max_iterations + 1):
        response = await client.responses.create(
            **common, input=next_input, previous_response_id=previous_response_id
        )
        calls = [item for item in response.output if item.type == "function_call"]
        step = TraceStep(number=iteration, reasoning=_reasoning_text(response.output))
        trace.append(step)

        if not calls:  # natural exit: the model answered without asking for more tools
            estimate, warnings, stop = _finish(_final_text(response.output), calculated_total)
            log.info("agent_finished", iterations=iteration, stop_reason=stop, warnings=len(warnings))
            return AgentResult(
                estimate=estimate, trace=trace, stop_reason=stop, warnings=warnings,
                iterations=iteration,
            )

        outputs = []
        for call in calls:
            result, record = await _run_tool(registry, call)
            step.calls.append(record)
            if call.name == "calculate_estimate" and not record.is_error:
                calculated_total = result["total_hours"]
            log.info("agent_step", step=iteration, tool=call.name, error=record.is_error)
            outputs.append(
                {"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)}
            )
        next_input = outputs
        previous_response_id = response.id

    log.error("agent_max_iterations", max_iterations=max_iterations)
    return AgentResult(
        estimate=None, trace=trace, stop_reason="max_iterations",
        warnings=[f"stopped after {max_iterations} iterations without a final answer"],
        iterations=max_iterations,
    )


def _finish(text: str, calculated_total: float | None) -> tuple[AgentEstimate | None, list[str], StopReason]:
    try:
        estimate = AgentEstimate.model_validate_json(text)
    except ValidationError as exc:
        return None, [f"final answer is not a valid estimate: {str(exc)[:300]}"], "no_output"
    return estimate, _check_coherence(estimate, calculated_total), "completed"


def format_trace(result: AgentResult) -> str:
    """Human-readable trace: per step, reasoning + action + observation."""
    lines: list[str] = []
    for step in result.trace:
        lines.append(f"STEP {step.number}")
        lines.append(f"  reasoning:   {step.reasoning or '(no summary emitted)'}")
        if not step.calls:
            lines.append("  action:      final_answer")
            lines.append("  observation: -")
        for call in step.calls:
            args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.arguments.items())
            lines.append(f"  action:      {call.name}({args})")
            lines.append(f"  observation: {call.observation}")
        lines.append("")
    lines.append(f"stop_reason: {result.stop_reason} after {result.iterations} iteration(s)")
    for warning in result.warnings:
        lines.append(f"warning: {warning}")
    if result.estimate:
        est = result.estimate
        lines.append("")
        lines.append(f"ESTIMATE total={est.total_hours:g}h confidence={est.confidence}")
        lines.append(est.summary)
        for c in est.components:
            refs = ", ".join(c.reference_budget_ids) or "none"
            flag = " [UNBUDGETED]" if c.unbudgeted else ""
            lines.append(f"- {c.name}: {c.estimated_hours:g}h{flag} (refs: {refs}) {c.rationale}")
        for assumption in est.assumptions:
            lines.append(f"assumption: {assumption}")
    return "\n".join(lines)
