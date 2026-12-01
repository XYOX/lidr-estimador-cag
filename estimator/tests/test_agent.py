"""Agent tools (deterministic) and the manual loop, driven by a scripted fake Responses client."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.agent.loop import build_registry, format_trace, run_agent
from app.agent.tools import TOOLS, calculate_estimate

FINAL = {
    "summary": "s",
    "components": [
        {"name": "backend", "estimated_hours": 115.0, "reference_budget_ids": ["B1"],
         "unbudgeted": False, "rationale": "r"},
        {"name": "erp", "estimated_hours": 0.0, "reference_budget_ids": [],
         "unbudgeted": True, "rationale": "no precedent"},
    ],
    "total_hours": 115.0,
    "confidence": "medium",
    "assumptions": [],
}


def _call(name: str, arguments, call_id: str):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(type="function_call", name=name, arguments=args, call_id=call_id)


def _reasoning(text: str):
    return SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=text)])


def _message(payload: dict):
    part = SimpleNamespace(type="output_text", text=json.dumps(payload))
    return SimpleNamespace(type="message", content=[part])


def _response(rid: str, *items):
    return SimpleNamespace(id=rid, output=list(items))


class FakeClient:
    def __init__(self, responses: list) -> None:
        self.queue = list(responses)
        self.calls: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.queue.pop(0)


async def _search(query, filters):
    if "erp" in query:
        return []
    return [{"budget_id": "B1", "component": "Backend", "estimated_hours": 100.0}]


REGISTRY = build_registry(_search)


def test_calculate_estimate_uses_median_plus_contingency() -> None:
    result = calculate_estimate(
        {"components": [{"name": "a", "reference_amounts": [100.0, 300.0, 200.0]}]}
    )
    assert result["components"][0]["estimated_hours"] == 230.0  # median 200 * 1.15
    assert result["total_hours"] == 230.0


def test_calculate_estimate_never_invents_a_number_for_missing_references() -> None:
    result = calculate_estimate({"components": [{"name": "erp", "reference_amounts": []}]})
    item = result["components"][0]
    assert item["estimated_hours"] == 0.0 and item["unbudgeted"] is True
    assert "unbudgeted: erp" in result["summary"]


def _strict_ok(schema: dict) -> bool:
    """Strict mode: every object lists all its properties as required and forbids extras."""
    if schema.get("type") == "object" or "properties" in schema:
        if schema.get("additionalProperties") is not False:
            return False
        if set(schema.get("required", [])) != set(schema.get("properties", {})):
            return False
        if not all(_strict_ok(p) for p in schema["properties"].values()):
            return False
    if "items" in schema and not _strict_ok(schema["items"]):
        return False
    return True


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t["name"])
def test_tool_schemas_are_flat_and_strict(tool) -> None:
    assert tool["type"] == "function" and tool["strict"] is True
    assert "function" not in tool  # Responses API: name/parameters sit at the top level
    assert _strict_ok(tool["parameters"])


async def test_loop_chains_tool_results_by_call_id_and_stops_naturally() -> None:
    client = FakeClient([
        _response("r1", _reasoning("two components"),
                  _call("search_budgets", {"query": "backend api", "filters": None}, "c1"),
                  _call("search_budgets", {"query": "erp integration", "filters": None}, "c2")),
        _response("r2", _reasoning("cost them"),
                  _call("calculate_estimate", {"components": [
                      {"name": "backend", "reference_amounts": [100.0]},
                      {"name": "erp", "reference_amounts": []}]}, "c3")),
        _response("r3", _message(FINAL)),
    ])

    result = await run_agent(client, "transcript", REGISTRY, model="m", effort="medium")

    assert result.stop_reason == "completed" and result.iterations == 3
    assert result.warnings == []
    assert result.estimate.total_hours == 115.0
    first, second, third = client.calls
    assert first["input"] == "transcript" and first["previous_response_id"] is None
    assert second["previous_response_id"] == "r1"
    assert [o["call_id"] for o in second["input"]] == ["c1", "c2"]
    assert all(o["type"] == "function_call_output" for o in second["input"])
    assert third["previous_response_id"] == "r2" and third["input"][0]["call_id"] == "c3"
    assert all(c["tools"] is TOOLS and c["instructions"] for c in client.calls)

    assert [len(s.calls) for s in result.trace] == [2, 1, 0]
    assert result.trace[0].reasoning == "two components"
    assert result.trace[0].calls[1].observation == "0 items"
    text = format_trace(result)
    assert "STEP 1" in text and "action:      search_budgets(" in text and "final_answer" in text


async def test_loop_stops_at_max_iterations_instead_of_spinning() -> None:
    forever = [_response(f"r{i}", _call("search_budgets", {"query": "x", "filters": None}, f"c{i}"))
               for i in range(3)]
    client = FakeClient(forever)

    result = await run_agent(client, "t", REGISTRY, max_iterations=3)

    assert result.stop_reason == "max_iterations" and result.estimate is None
    assert len(client.calls) == 3 and len(result.trace) == 3


async def test_bad_arguments_and_unknown_tool_reach_the_model_as_errors() -> None:
    client = FakeClient([
        _response("r1", _call("search_budgets", "{not json", "c1"),
                  _call("teleport", {}, "c2")),
        _response("r2", _message(FINAL)),
    ])

    result = await run_agent(client, "t", REGISTRY)

    assert result.stop_reason == "completed"
    assert all(c.is_error for c in result.trace[0].calls)
    sent = [json.loads(o["output"]) for o in client.calls[1]["input"]]
    assert all("error" in s for s in sent)


async def test_coherence_warnings_when_total_does_not_match_the_tool() -> None:
    bad = dict(FINAL, total_hours=999.0)
    client = FakeClient([
        _response("r1", _call("calculate_estimate",
                              {"components": [{"name": "b", "reference_amounts": [100.0]}]}, "c1")),
        _response("r2", _message(bad)),
    ])

    result = await run_agent(client, "t", REGISTRY)

    assert any("differs from calculate_estimate" in w for w in result.warnings)
    assert any("components sum to" in w for w in result.warnings)


async def test_invalid_final_answer_is_reported_not_raised() -> None:
    client = FakeClient([_response("r1", _message({"summary": "only"}))])
    result = await run_agent(client, "t", REGISTRY)
    assert result.stop_reason == "no_output" and result.estimate is None and result.warnings


# ---- HTTP endpoint ----------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from app.agent.router import get_agent_client, get_tool_registry  # noqa: E402
from app.main import app  # noqa: E402

LONG_TRANSCRIPT = "Discovery meeting about a logistics platform. " * 5


def _endpoint(client_double):
    app.dependency_overrides[get_agent_client] = lambda: client_double
    app.dependency_overrides[get_tool_registry] = lambda: REGISTRY
    return TestClient(app)


def test_agent_endpoint_returns_estimate_and_trace() -> None:
    fake = FakeClient([
        _response("r1", _reasoning("search"), _call("search_budgets", {"query": "backend", "filters": None}, "c1")),
        _response("r2", _call("calculate_estimate", {"components": [{"name": "b", "reference_amounts": [100.0]}]}, "c2")),
        _response("r3", _message(dict(FINAL, total_hours=115.0))),
    ])
    try:
        response = _endpoint(fake).post("/api/v1/estimate/agent", json={"transcript": LONG_TRANSCRIPT})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["stop_reason"] == "completed" and body["estimate"]["total_hours"] == 115.0
    assert [len(s["calls"]) for s in body["trace"]] == [1, 1, 0]


def test_agent_endpoint_is_502_with_the_trace_when_the_loop_does_not_converge(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_MAX_ITERATIONS", "2")
    from app.config import get_settings

    get_settings.cache_clear()
    fake = FakeClient([_response(f"r{i}", _call("search_budgets", {"query": "x", "filters": None}, f"c{i}")) for i in range(2)])
    try:
        response = _endpoint(fake).post("/api/v1/estimate/agent", json={"transcript": LONG_TRANSCRIPT})
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
    assert response.status_code == 502
    body = response.json()
    assert body["stop_reason"] == "max_iterations" and body["estimate"] is None and len(body["trace"]) == 2


def test_agent_endpoint_rejects_a_short_transcript() -> None:
    try:
        response = _endpoint(FakeClient([])).post("/api/v1/estimate/agent", json={"transcript": "too short"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
