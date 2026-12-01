# Session 12: hand-built estimation agent

Code: `app/agent/` (`tools.py`, `loop.py`, `schemas.py`, `run.py`), prompt in
`app/prompts/agent/v1/system.j2`, tests in `tests/test_agent.py`.

Run (needs Postgres with the corpus ingested and `OPENAI_API_KEY`):

```bash
uv run python -m app.agent.run exercises/session-12/sample_transcript_complex.txt \
    --model gpt-5 --effort medium --out exercises/session-12/trace_complex.txt
# offline loop debugging with the course stub: add --stub; cheap debugging: --model gpt-5-mini --effort minimal
```

The agent is also served by the AI service: `POST /api/v1/estimate/agent` with
`{"transcript": "..."}` returns `{estimate, trace, stop_reason, warnings, iterations}`; the
business backend does not see the loop. Model, effort and iteration cap come from
`AGENT_MODEL`, `AGENT_REASONING_EFFORT` and `AGENT_MAX_ITERATIONS`. A run that does not end in
a valid estimate is HTTP 502 with the trace, never a 200 with a null estimate.

```bash
uvicorn app.main:app --port 8000
curl -X POST localhost:8000/api/v1/estimate/agent -H 'Content-Type: application/json' \
  -d "$(python3 -c 'import json;print(json.dumps({"transcript": open("exercises/session-12/sample_transcript_complex.txt").read()}))')"
```

`search_budgets` wraps the Session 10 retrieval (hybrid + cross-encoder rerank) and
`calculate_estimate` is deterministic (median of the references + 15% contingency; empty
references cost 0 and are flagged `unbudgeted`, never an invented number).

## Delivered trace

`trace_complex.txt` (gpt-5, effort medium, `sample_transcript_complex.txt`): 7 iterations,
5 `search_budgets` calls (4 of them in parallel in step 1), 1 `calculate_estimate`, stops on
its own, total 644 h, confidence low.

| Component | Hours | Reference |
|---|---|---|
| Business backend + REST API | 0 (unbudgeted) | none comparable found |
| SAP ERP integration | 0 (unbudgeted) | none comparable found |
| Delivery driver mobile app | 483 | BUD-2024-014 Mobile client (420 h + 15%) |
| Analytics dashboard | 161 | BUD-2022-052 Operations reports (140 h + 15%) |

## What the first run taught (kept in `trace_complex_v1_sector_filter.txt`)

The first version of the `filters` description invited the model to narrow by sector. It passed
`sector="logistics"` on almost every search, and since the corpus has a single logistics budget
(4 chunks), steps 1, 2, 5, 6 and 7 returned the same four items and the mobile precedent (a
fintech Flutter client) was never reachable: 9 iterations, 161 h, three of four components
unbudgeted. I changed only the tool descriptions (filters are optional and exclude results, so
default to null) and re-ran: the mobile precedent appeared and the run took 7 iterations. The
tool descriptions are the lever, as the exercise says.

## Caveats

- The corpus is 6 budgets in English; it has no SAP integration and no business-domain backend,
  so two components are legitimately unbudgeted. The agent reports that instead of guessing.
- The agent writes its queries in English (told in the prompt) because the corpus is in English
  and the lexical branch uses the `english` text search config.
- `filters` (sector, year range) are applied after retrieval, not pushed into SQL.
- One real run per version: model behaviour varies between runs.
- Reasoning summaries appear with gpt-5 at `medium`; with `gpt-5-mini` at `minimal` none are
  emitted, and the trace says so.
