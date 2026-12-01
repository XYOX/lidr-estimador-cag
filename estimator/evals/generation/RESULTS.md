# RAGAS baseline: grounded generation with line-level citations (Session 11)

Pipeline per query: hybrid retrieval (no rerank, top 5) -> `gpt-4o-mini` via
`client.responses.parse` with the line-cited `Estimate` schema -> `verify_citations`.
Judge: `gpt-4o-mini`, embeddings `text-embedding-3-small`, RAGAS 0.4.4. Golden set:
`evals/retrieval/golden_set.json` (5 queries, now with `ground_truth`).
Values are the mean of 3 full runs (generation and judge are both stochastic).

| Query | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| ecommerce_loyalty | 0.77 | 0.20 | 1.00 | 0.67 |
| mobile_banking | 0.87 | 0.59 | 0.33 | 0.93 |
| telehealth | 0.71 | 0.46 | 0.94 | 0.50 |
| jwt_rbac | 0.81 | 0.61 | 1.00 | 0.50 |
| insurance_claims | 0.77 | 0.54 | 1.00 | 0.60 |
| **mean** | **0.79** | **0.48** | **0.86** | **0.64** |

Run-to-run spread (max - min over the 3 runs) is 0.18-0.35 on faithfulness and up to 0.61 on
answer_relevancy, so differences below roughly 0.3 between queries are noise.

Citations (`verify_citations`, all 15 query-runs): 0 dangling citations, 0 retries. Lines
marked `no_data`: 2 in `ecommerce_loyalty` in every run, 0 elsewhere.

## Note

What bothers me most: **answer_relevancy is low (0.20 in ecommerce) because the generator is
honest**. For ecommerce it adds two lines the query never asked for (authentication, inventory
sync), pulled in by distractor chunks, and marks them "insufficient data" with 0 hours; RAGAS
reads that as a non-committal answer and scores relevancy near 0, so the metric penalises the
exact behaviour the insufficient-context policy asks for. **Context recall is middling
(0.50-0.67) in telehealth, jwt_rbac and insurance** and I do not trust it yet: the ground truth
was written by me from the same corpus, so part of the gap is wording mismatch between the
reference and the chunks, not missing evidence. And **faithfulness (0.79) is not hurt by the
coarse-citation problem any more, but only after a fix on my side**: my first run fed RAGAS the
bare chunk text, while the answer and reference cite chunk ids that only exist in the
`<source>` wrapper the generator saw, which dropped faithfulness to 0.52 (one run); contexts
are now the exact blocks the generator received.

## Unexplained

`mobile_banking` context_precision is 0.33 in every run although all four relevant chunks are
ranked first. I have not diagnosed it; the likely suspect is the judge, not retrieval.

## Limitations

- Generator and judge are the same model (`gpt-4o-mini`), which tends to inflate faithfulness.
- `ground_truth` was drafted by me from the historical hours of the annotated chunks. It needs
  an expert's review, and it makes context_recall partly circular.
- The retrieval stack is Session 10's (hybrid, no rerank). The query reformulation, expansion,
  multi-index routing and temporal filtering of the support repo's `session_10_live` branch were
  not ported: the queries are the golden-set descriptions, retrieved as they are.
- 5 queries, 24-chunk corpus.

Reproduce:

```bash
export DATABASE_URL=postgresql+asyncpg://estimator:estimator@localhost:5433/estimator
uv run python -m evals.generation.run_ragas --repeats 3 --out evals/generation/results.json
```
