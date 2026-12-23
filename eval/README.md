# CareerPilot Retrieval Evaluation

Reproducible benchmark suite evaluating dense, sparse, hybrid RRF, and cross-encoder reranked retrieval across 90 queries (60 Easy, 30 Hard) against the full **35,963-chunk / 6,804-job** Qdrant index.

## Structure

- `eval/data/` — Read-only benchmark inputs:
  - `queries.jsonl` (60 easy queries) & `queries_hard.jsonl` (30 hard queries)
  - `labels_extended.jsonl` (9,050 LLM-judged labels from `gemini-3.1-flash-lite`; not human-validated)
  - `pooled_candidates.json` (historical pooled candidates)
  - `judge_agreement_300.json` (300-pair inter-judge consistency audit)
  - `synthetic_cvs.jsonl` (25 synthetic CV profiles across 9 role tracks for Phase 2 CV matching regression checks)
- `eval/cv_benchmark.py` — Phase 2 CV matching regression benchmark writing `eval/cache/cv_benchmark.json`.
- `eval/metrics.py` — Single canonical metrics module applying the zero-strict query exclusion rule (`N = 86 / 57 / 29`) across all strict metrics, CIs, and paired bootstrap tests.
- `eval/pipeline.py` — Staged pipeline (`collect`, `latency`, `metrics`) writing `eval/cache/candidates.json`, `eval/cache/latencies.json`, and `eval/results.json`.
- `eval/report.py` — Renders `eval/results.md` exclusively from `eval/results.json` with zero hardcoded numbers.
- `eval/run.py` — Single CLI entrypoint.

## How to Reproduce

1. Start the Qdrant server backed by the full 35,963-chunk index (`qdrant_storage/`):
   ```powershell
   $env:QDRANT__STORAGE__STORAGE_PATH = ".\qdrant_storage"
   .\bin\qdrant.exe --disable-telemetry
   ```
   Ensure `QDRANT_URL=http://127.0.0.1:6333` is active in `.env`.
2. Verify index completeness:
   ```powershell
   python knowledge-base/verify_indexing.py
   ```
3. Run the full evaluation (candidate collection, live latency measurement, metrics, report) and determinism check:
   ```powershell
   python eval/run.py --stages all --check-determinism
   ```
4. Recompute metrics and regenerate `eval/results.md` from cached candidates and latencies without re-querying Qdrant/GPU:
   ```powershell
   python eval/run.py --stages from-cache --check-determinism
   ```
