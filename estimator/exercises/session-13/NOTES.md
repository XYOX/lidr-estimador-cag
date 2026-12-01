# Session 13: the estimation flow as a LangGraph graph

Code: `app/graph/` (`state.py`, `schemas.py`, `nodes.py`, `build.py`, `checkpointer.py`,
`observability.py`, `router.py`, `run.py`), prompts in `app/prompts/graph/v1/`, tests in
`tests/test_graph.py`. `POST /api/v1/estimate/graph` keeps the contract (transcript in, structured
estimate + `status` out); the business backend does not see the graph.

```
START -> extract_requirements -> classify_components -> search_budgets -> generate_estimate
      -> validate_and_consolidate -+-> finalize_validated ----> END   (no issues: "validated")
                                   +-> finalize_needs_review -> END   (any issue: "needs_review")
```

## Levels

- **Level 1.** `EstimationState` is a `TypedDict` with two accumulator fields (`budget_matches`,
  `errors`, `Annotated[..., operator.add]`). The five nodes return partial updates; their
  dependencies (LLM client, retrieval) are bound by `make_nodes`, so the bodies use no globals.
  `search_budgets` is sequential, one component after another, reusing the Session 12 tool that
  wraps the Session 9-10 retrieval. Hours are computed by `calculate_estimate` (median + 15%) from
  the references the model selected; the model never writes a number.
- **Level 2.** `AsyncPostgresSaver` on the project's PostgreSQL (same database as pgvector, its own
  `checkpoint*` tables, ignored by Alembic via `include_object`). The `estimation_id` is the
  `thread_id`: each run leaves 8 checkpoints. Observability is **Logfire** (not LangSmith): one span
  per node, a child span per component search, and the OpenAI/DB calls nested underneath through
  the httpx/asyncpg instrumentation.
- **Level 3 (optional, done).** The fixed `validate_and_consolidate -> END` edge is conditional.
  It adds two tiny terminal nodes that set `status`. Nothing else (no retry, fallback or HITL).

## Evidence

- `run_complex.txt`: console output of one real run on `sample_transcript_complex.txt` (per-node
  timings, final estimate): `validated`, 4 components, 47.5 s.
- `trace_complex.txt`: the Logfire span tree of that same run (62 lines, raw, with the HTTP and SQL
  child spans).
- `run_complex_v1_loose_prompts.txt`: the first run, kept as evidence (see below).
- Postgres after the runs: `est-complex-001`, `est-complex-002`, `est-http-001`, 8 checkpoints each.

## Logfire link

Spans are exported to Logfire only with a `LOGFIRE_TOKEN` in the environment; I had none, so the
trace here is the local console output. To get a shareable trace link:

```bash
export LOGFIRE_TOKEN=<write token of your Logfire project>
LOGFIRE_CONSOLE=true uv run python -m app.graph.run exercises/session-13/sample_transcript_complex.txt
```

## What the runs showed

- **The first run was bad because of my prompts, not the wiring.** It produced 6 components for a
  4-piece project (two were artifacts: "Platform Consolidation & Scope" and "Technical Architecture
  & Infrastructure") and accepted patient records (`EHR-003`) as a precedent for "replacing
  spreadsheets": 1449 h, `needs_review`. I tightened the classification prompt (only things the
  client wants built) and the comparability rule, and the second run gave 4 components, 1587 h,
  `validated`.
- **`validated` only means structurally sound**: totals add up, cited budgets were really
  retrieved, nothing is unbudgeted. It does not judge relevance: "SAP ERP Integration" is costed
  from a nightly warehouse-ERP stock sync (440 h + 15%), a plausible but loose precedent.
- **Where the time goes (sequential)**: the LLM nodes take 8-17 s each. `search_budgets` is 11 s,
  of which about 8 s is the cross-encoder loading on its first use (the trace shows dozens of
  Hugging Face HEAD requests) and about 0.8 s per component after that. Warm, the sequential search
  is cheap; the LLM nodes dominate.
- The dependency-resolution order of FastAPI opens the checkpointer pool before it rejects an
  invalid body with a 422; harmless, but a wasted connection on bad requests.

## Caveats

- `sample_transcript_complex.txt` here is the Session 12 file; if the Session 13 pack ships a
  different one, swap it in `exercises/session-13/`.
- Model: `gpt-5-mini`, effort `low` (`GRAPH_MODEL`, `GRAPH_REASONING_EFFORT`), chosen for cost.
- One real run per prompt version; model behaviour varies between runs.
- Reusing an `estimation_id` starts a new run on the same thread (state is merged over the old
  checkpoint); use a fresh id per estimation.
