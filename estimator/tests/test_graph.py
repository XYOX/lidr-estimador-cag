"""Estimation graph: state reducers, sequential flow, conditional edge, thread_id, endpoint."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from app.agent.router import get_agent_client
from app.graph.build import build_graph, route_after_validation
from app.graph.checkpointer import checkpointer_conninfo, get_checkpointer
from app.graph.nodes import GraphDeps, _consolidate, _validation_issues, make_nodes
from app.graph.router import get_search_fn
from app.graph.schemas import (
    ClassifiedComponent,
    ClassifiedComponents,
    ComponentSelection,
    EstimateDraft,
    ExtractedRequirements,
)
from app.main import app

TRANSCRIPT = "Discovery meeting about a logistics platform with several unrelated parts. " * 3

CATALOG = {
    "backend": [
        {"budget_id": "B1", "chunk_id": "B1::API", "component": "Orders API", "description": "d",
         "estimated_hours": 100.0},
        {"budget_id": "B2", "chunk_id": "B2::API", "component": "Tracking API", "description": "d",
         "estimated_hours": 300.0},
    ],
    "erp": [],
}


class FakeClient:
    """``responses.parse`` double: answers by the requested output model."""

    def __init__(self, *, erp_has_reference: bool = False, invent_id: bool = False) -> None:
        self.erp_has_reference = erp_has_reference
        self.invent_id = invent_id
        self.calls: list[str] = []
        self.responses = SimpleNamespace(parse=self._parse)

    async def _parse(self, *, model, input, text_format, reasoning):
        self.calls.append(text_format.__name__)
        if text_format is ExtractedRequirements:
            parsed = ExtractedRequirements(requirements=["Build an orders API", "Sync with SAP"])
        elif text_format is ClassifiedComponents:
            parsed = ClassifiedComponents(components=[
                ClassifiedComponent(name="backend", category="backend", requirement_indexes=[0]),
                ClassifiedComponent(name="erp", category="integration", requirement_indexes=[1]),
            ])
        else:
            backend_ids = ["B1::API", "B2::API"] + (["GHOST::X"] if self.invent_id else [])
            parsed = EstimateDraft(
                summary="s", confidence="medium", assumptions=["a"],
                selections=[
                    ComponentSelection(component="backend", reference_chunk_ids=backend_ids, rationale="r"),
                    ComponentSelection(component="erp", reference_chunk_ids=[], rationale="none"),
                ],
            )
        return SimpleNamespace(output_parsed=parsed)


async def _search(query: str, filters):
    key = "erp" if query.startswith("erp") else "backend"
    return CATALOG[key]


def _graph(client: FakeClient, saver=None):
    deps = GraphDeps(client=client, search=_search, model="m", effort="low")
    return build_graph(saver or MemorySaver(), deps)


async def test_graph_runs_sequentially_and_ends_in_needs_review_with_an_unbudgeted_component() -> None:
    graph = _graph(FakeClient())
    order = []
    async for update in graph.astream(
        {"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "t1"}}, stream_mode="updates"
    ):
        order.extend(update)

    assert order == [
        "extract_requirements", "classify_components", "search_budgets",
        "generate_estimate", "validate_and_consolidate", "finalize_needs_review",
    ]


async def test_accumulator_reducer_merges_matches_and_errors_across_nodes() -> None:
    result = await _graph(FakeClient()).ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "t2"}})

    assert {m["component"] for m in result["budget_matches"]} == {"backend"}
    assert len(result["budget_matches"]) == 2
    assert any("erp" in e and "unbudgeted" in e for e in result["errors"])
    assert result["status"] == "needs_review"


async def test_hours_are_computed_from_the_selected_references() -> None:
    result = await _graph(FakeClient()).ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "t3"}})

    backend = next(c for c in result["estimate"]["components"] if c["name"] == "backend")
    assert backend["estimated_hours"] == 230.0  # median(100, 300) = 200, +15%
    assert backend["reference_budget_ids"] == ["B1", "B2"]
    erp = next(c for c in result["estimate"]["components"] if c["name"] == "erp")
    assert erp["unbudgeted"] is True and erp["estimated_hours"] == 0.0
    assert result["estimate"]["total_hours"] == 230.0


async def test_a_reference_the_model_invented_is_dropped_not_cited() -> None:
    result = await _graph(FakeClient(invent_id=True)).ainvoke(
        {"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "t4"}}
    )
    backend = next(c for c in result["estimate"]["components"] if c["name"] == "backend")
    assert backend["reference_budget_ids"] == ["B1", "B2"]


async def test_fully_budgeted_estimate_is_validated() -> None:
    CATALOG["erp"] = [{"budget_id": "B3", "chunk_id": "B3::SAP", "component": "SAP sync",
                       "description": "d", "estimated_hours": 400.0}]
    client = FakeClient()

    async def draft_all(*, model, input, text_format, reasoning):
        if text_format is EstimateDraft:
            return SimpleNamespace(output_parsed=EstimateDraft(
                summary="s", confidence="high", assumptions=[],
                selections=[
                    ComponentSelection(component="backend", reference_chunk_ids=["B1::API"], rationale="r"),
                    ComponentSelection(component="erp", reference_chunk_ids=["B3::SAP"], rationale="r"),
                ]))
        return await FakeClient._parse(client, model=model, input=input, text_format=text_format, reasoning=reasoning)

    client.responses = SimpleNamespace(parse=draft_all)
    try:
        result = await _graph(client).ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "t5"}})
    finally:
        CATALOG["erp"] = []

    assert result["errors"] == [] and result["status"] == "validated"
    assert result["estimate"]["total_hours"] == 115.0 + 460.0


async def test_every_run_is_checkpointed_under_its_thread_id() -> None:
    saver = MemorySaver()
    graph = _graph(FakeClient(), saver)
    await graph.ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "est-42"}})

    snapshot = await graph.aget_state({"configurable": {"thread_id": "est-42"}})
    assert snapshot.values["status"] == "needs_review"
    assert await graph.aget_state({"configurable": {"thread_id": "other"}}) is not None
    assert (await graph.aget_state({"configurable": {"thread_id": "other"}})).values == {}


async def test_nodes_return_partial_updates_without_mutating_the_state() -> None:
    nodes = make_nodes(GraphDeps(client=FakeClient(), search=_search, model="m", effort="low"))
    state = {"transcript": TRANSCRIPT}

    update = await nodes["extract_requirements"](state)

    assert set(update) == {"requirements"}
    assert state == {"transcript": TRANSCRIPT}


def test_route_after_validation() -> None:
    assert route_after_validation({"errors": []}) == "validated"
    assert route_after_validation({}) == "validated"
    assert route_after_validation({"errors": ["x"]}) == "needs_review"


def test_validation_catches_incoherent_totals_and_phantom_budgets() -> None:
    state = {
        "components": [{"name": "a", "category": "backend", "description": ""}],
        "budget_matches": [],
        "estimate": {
            "summary": "s", "confidence": "low", "assumptions": [], "total_hours": 10.0,
            "components": [{"name": "a", "estimated_hours": 50.0, "reference_budget_ids": ["GHOST"],
                            "unbudgeted": False, "rationale": "r"}],
        },
    }
    issues = _validation_issues(state)
    assert any("sum to" in i for i in issues)
    assert any("never retrieved" in i for i in issues)
    assert _validation_issues({"estimate": None}) == ["no estimate was generated"]


def test_consolidate_flags_components_the_model_forgot() -> None:
    state = {"components": [{"name": "a", "category": "backend", "description": ""}], "budget_matches": []}
    draft = EstimateDraft(summary="s", confidence="weird", selections=[], assumptions=[])
    estimate = _consolidate(state, draft)
    assert estimate["components"][0]["unbudgeted"] is True
    assert estimate["confidence"] == "low"  # an unknown confidence label never leaks through


def test_checkpointer_uses_a_plain_libpq_url() -> None:
    assert checkpointer_conninfo().startswith("postgresql://")


def test_graph_endpoint_keeps_the_contract_and_uses_the_estimation_id_as_thread() -> None:
    saver = MemorySaver()

    async def _saver():
        return saver

    app.dependency_overrides[get_agent_client] = lambda: FakeClient()
    app.dependency_overrides[get_search_fn] = lambda: _search
    app.dependency_overrides[get_checkpointer] = _saver
    try:
        response = TestClient(app).post(
            "/api/v1/estimate/graph", json={"transcript": TRANSCRIPT, "estimation_id": "est-7"}
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["estimation_id"] == "est-7" and body["status"] == "needs_review"
    assert body["estimate"]["total_hours"] == 230.0 and body["issues"]
    assert saver.get_tuple({"configurable": {"thread_id": "est-7"}}) is not None


def test_graph_endpoint_is_502_when_a_node_fails() -> None:
    class Broken(FakeClient):
        async def _parse(self, **kwargs):
            raise RuntimeError("boom")

    broken = Broken()
    broken.responses = SimpleNamespace(parse=broken._parse)
    app.dependency_overrides[get_agent_client] = lambda: broken
    app.dependency_overrides[get_search_fn] = lambda: _search

    async def _saver():
        return MemorySaver()

    app.dependency_overrides[get_checkpointer] = _saver
    try:
        response = TestClient(app).post("/api/v1/estimate/graph", json={"transcript": TRANSCRIPT})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502


@pytest.mark.parametrize("payload", [{"transcript": "short"}, {}])
def test_graph_endpoint_validates_the_request(payload) -> None:
    # FastAPI resolves dependencies before reporting the 422: stub them so no Postgres is touched.
    async def _saver():
        return MemorySaver()

    app.dependency_overrides[get_agent_client] = lambda: FakeClient()
    app.dependency_overrides[get_search_fn] = lambda: _search
    app.dependency_overrides[get_checkpointer] = _saver
    try:
        assert TestClient(app).post("/api/v1/estimate/graph", json=payload).status_code == 422
    finally:
        app.dependency_overrides.clear()
