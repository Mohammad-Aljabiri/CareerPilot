# CareerPilot Retrieval Evaluation Benchmark

This directory contains the complete evaluation benchmark datasets, evaluation harnesses, analysis scripts, and reproducibility artifacts for the **CareerPilot** hybrid retrieval and Cross-Encoder reranking architecture.

---

## 1. Evaluation Pipeline Order

The evaluation artifacts are generated and executed in a strict 7-stage pipeline:

```mermaid
flowchart TD
    Q["1. Queries<br/><code>queries.jsonl</code> (60) + <code>queries_hard.jsonl</code> (30)"] --> Pool["2. Candidate Pooling<br/><code>pooled_candidates.json</code>"]
    Pool --> Judge["3. LLM Judge Labels<br/><code>labels.jsonl</code> (3,299 ratings)"]
    Judge --> Extended["4. Extended Depth-50 Judging<br/><code>labels_extended.jsonl</code> (7,449 ratings)"]
    Extended --> Consistency["5. Judge Consistency & Unification<br/><code>judge_consistency_sample.py</code>"]
    Consistency --> Cache["6. Pre-Scored Candidate Cache<br/><code>candidates_scored_50.json</code>"]
    Cache --> Ablation["7. Ablation & Significance Tests<br/><code>run_ablation.py</code>"]
    Ablation --> Output["8. Benchmark Outputs<br/><code>results.json</code> & <code>results.md</code>"]
```

1. **Queries** (`eval/queries.jsonl`, `eval/queries_hard.jsonl`): 90 total queries (60 easy/keyword queries, 30 hard/conceptual queries).
2. **Candidate Pooling** (`eval/pooled_candidates.json`): Candidate pooling across first-stage retrieval systems (dense, sparse, hybrid) up to depth 50.
3. **LLM Judge Labels** (`eval/labels.jsonl`, `eval/generate_labels.py`): Initial 3,299 relevance ratings generated with an LLM judge using 3-point graded relevance (0 = Irrelevant, 1 = Relevant, 2 = Highly Relevant).
4. **Extended Depth-50 Judging** (`eval/labels_extended.jsonl`, `eval/judge_extended_labels.py`): Blinded evaluation of all previously unjudged candidates retrieved up to depth 50 across all configurations (dense, sparse, hybrid, reranker depths 10/15/20/50), expanding the dataset to 7,449 ratings (`added_after_pooling: true`).
5. **Judge Consistency & Provenance Unification** (`eval/judge_consistency_sample.py`, `eval/rejudge_with_original_model.py`, `eval/cache/judge_agreement_300.json`): Inter-judge consistency evaluated across a 300-pair stratified sample between `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite` ($\kappa_w = 0.6815$). Because $\kappa_w < 0.70$, 100% of candidate labels were re-judged using the original model (`gemini-3.1-flash-lite`) to guarantee uniform single-judge provenance.
6. **Pre-Scored Candidate Cache** (`eval/build_candidate_cache.py`, `eval/cache/candidates_scored_50.json`): Caches top-50 candidates per query with pre-computed BGE-M3 and BGE-Reranker-v2-m3 scores across precision (FP16 vs. FP32) and sequence length (256 vs. 192) configurations, enabling deterministic GPU-independent evaluation.
7. **Ablation & Significance Testing** (`eval/run_ablation.py`, `eval/check_determinism.py`): Evaluates retrieval architectures across Combined (90), Easy (60), and Hard (30) splits with 95% bootstrap confidence intervals and paired bootstrap tests (10,000 resamples, fixed seed 42), generating `eval/results.json` and `eval/results.md`.

---

## 2. Model & Judge Provenance

All 7,449 candidate relevance ratings in `eval/labels_extended.jsonl` were produced by a single judge model:
- **Judge Model**: `gemini-3.1-flash-lite` (temperature=0.0, blinded prompt without retrieval system indicators).
- **Ratings Total**: 7,449 entries.
- **Single-Model Consistency**: 100% of records originate from `gemini-3.1-flash-lite`.

---

## 3. Canonical Files & Checksums

To ensure deterministic evaluation without requiring local GPU reranking, `eval/cache/candidates_scored_50.json` is tracked in git. Its canonical SHA-256 checksum is:

```text
e2bb9bd4ec0125da0569b45e45128bbefe62d35e424cecf9590e937edad95c41
```

If this file is rebuilt via `eval/build_candidate_cache.py`, `eval/reproduce.sh` automatically computes its SHA-256 and warns if it differs from the canonical hash.

---

## 4. Human Validation Tooling

- `eval/spot_check_blind.csv`: Contains **120 stratified candidate pairs** (60 easy, 60 hard) sampled across relevance score categories (0, 1, 2) with judge scores omitted.
- `eval/spot_check_key.csv`: Ground-truth key mapping each item to its LLM judge score and query category.
- **Validation Status**: These files are **unlabeled, optional tooling** created for human-in-the-loop review. **NO human validation was performed**; all reported benchmark metrics are derived from LLM judge annotations.

---

## 5. How to Run & Reproduce

### Full Reproduction & Determinism Check
Run the master bash reproduction script from the repository root:

```bash
./eval/reproduce.sh --check-determinism
```

This runs the complete evaluation pipeline twice with fixed seed 42 and verifies that all 1,412 programmatic metrics in `eval/results.json` match identically across runs.

### Standard Evaluation Run
```bash
python eval/run_ablation.py
```

Outputs are written to:
- `eval/results.json`: Programmatic machine-readable results.
- `eval/results.md`: Full Markdown evaluation report.
- `knowledge-base/data/eval_results.json`: Synchronized frontend data artifact.

---

## 6. Known Limitations

1. **Small Synthetic Query Set**: The benchmark contains only 90 queries total (60 easy standard keyword queries; 30 hard conceptual / constraint-heavy queries). Queries were synthetically authored rather than sampled from real-world production search logs.
2. **LLM-Only Relevance Labels**: All 7,449 candidate ratings in `eval/labels_extended.jsonl` were generated exclusively by an LLM Judge (`gemini-3.1-flash-lite`, 100% unified provenance across all candidates) without human expert annotations. An inter-judge consistency audit against `gemini-3.5-flash-lite` on a 300-pair sample yielded 72.0% exact agreement and quadratic weighted kappa $\kappa_w = 0.6815$, demonstrating inherent LLM annotation variance.
3. **Pooling Bias & Zero Strict-Relevant Queries**: Ground-truth labels were gathered via system candidate pooling up to depth 50 across dense, sparse, and hybrid retrievers; unretrieved corpus items remain unjudged. Exactly 5 of the 90 queries (5.56%: `q23`, `q36`, `q57`, `h23`, `h26`) contain zero strict-relevant (score 2) documents in the candidate pool. In earlier versions, `compute_mrr()` returned 1.0 when the relevant target set was empty, adding an artificial +0.0556 baseline inflation. Under the corrected convention, queries with no strict targets return 0.0 and are excluded from strict MRR, strict P@5, and strict Recall@20 (evaluating $N=85$ queries: 57 Easy, 28 Hard). Graded metrics (nDCG@5, nDCG@10) and lenient metrics (Lenient P@5, Lenient Recall@20) evaluate across all queries ($N=90$, $N=60$, $N=30$) by assigning score 0 to non-relevant or unjudged items.
4. **In-Sample Default Configuration Selection**: Production defaults (depth 15 reranking, FP32 precision, max_length 192, balanced RRF 1:1) were tuned and selected directly on these 90 queries without a held-out test split, introducing potential in-sample optimization bias.
5. **Narrow Latency Conditions**: Measured end-to-end latencies (steady-state p50 = 1,144.0 ms, p95 = 1,176.4 ms for Depth 15, mean = 1,138.6 ms across all 90 queries with 3 warmups) reflect single-stream sequential execution on an NVIDIA GeForce GTX 1660 SUPER (Turing architecture, FP32, batch_size=16, max_length=192). These figures do not characterize concurrent server loads, distributed vector database architectures, or server-class accelerator throughput.
6. **Unified Shipped Default Configuration**: The shipped production configuration is explicitly centralized in `careerpilot/config.py` (`rerank_prefetch_limit=15`, `rerank_max_chunks_per_job=1`, `rerank_top_k=5`, `rerank_use_fp16=False`, `rerank_max_length=192`) and read identically by `/api/v1/search`, `/api/v1/query`, the latency benchmark, and evaluation runners. Under matched deduplication and prefetch settings, top-10 candidate agreement between offline and live pipelines reaches 96.22% to 99.33%.
7. **Evaluated Index Size**:
   - Clean Job Postings: 6,804 postings (`knowledge-base/data/jobs_clean.jsonl`)
   - Full Corpus Chunks: 35,963 chunks (`knowledge-base/data/job_chunks.jsonl`, served via `qdrant_storage/` at `QDRANT_URL=http://localhost:6333`)
   - Note: The pre-rebuild cached 90-query runs (`candidates_scored_50.json`, `live_pipeline_candidates.json`) actually ran against the embedded SQLite snapshot (`knowledge-base/qdrant_db`, 12,000 chunks / 2,350 unique jobs) because `QDRANT_URL` was commented out in `.env` (whereas earlier `pooled_candidates.json` had 1,200 chunks outside that 12,000-point store).

---

## 7. Removed One-Off Scripts

During the audit and cleanup of `eval/`, 10 one-off debugging and redundant files were permanently removed:

| Removed File | Reason for Removal |
| :--- | :--- |
| `eval/analyze_logs.py` | One-off debugging scratch used to inspect task-2987 log batches. |
| `eval/inspect_2987_groups.py` | One-off debugging scratch for inspecting candidate batch groupings. |
| `eval/parse_2987_batches.py` | One-off regex parser for inspecting raw API logs. |
| `eval/trace_task2987.py` | One-off script for tracing task-2987 execution. |
| `eval/test_reconstruction.py` | Temporary verification script for candidate reconstruction. |
| `eval/tag_judge_provenance.py` | Temporary audit script used to reconstruct judge models from log timestamps. |
| `eval/spot_check.csv` | Redundant unblinded copy superseded by `spot_check_blind.csv` + `spot_check_key.csv`. |
| `eval/labels_with_model.jsonl` | Duplicate of `labels.jsonl` with an intermediate model tag; unused by any test or pipeline script. |
| `eval/__pycache__/` | Ephemeral Python bytecode directory. |
| `eval/cache/unjudged_candidates.json` | Intermediate 7.9 MB pool collection file; all labels are now in `labels_extended.jsonl`. |

---

## 8. File Inventory

The remaining files in `eval/` are organized as follows:

| Directory / File | Size | Purpose |
| :--- | :---: | :--- |
| `eval/build_candidate_cache.py` | 5.4 KB | Rebuilds candidate cache across retrieval systems and depths. |
| `eval/check_determinism.py` | 1.9 KB | Programmatic bitwise metric equality checker. |
| `eval/compute_agreement.py` | 8.1 KB | Computes Cohen's kappa and accuracy for spot-check samples. |
| `eval/evaluate_live_pipeline.py` | 13.5 KB | Evaluates live production pipeline end-to-end vs. Hybrid RRF on all 90 queries. |
| `eval/generate_labels.py` | 15.8 KB | Pipeline script for initial candidate judging. |
| `eval/generate_spot_check.py` | 3.4 KB | Generates stratified spot-check samples from labeled data. |
| `eval/judge_consistency_sample.py` | 7.6 KB | Evaluates inter-judge consistency over 300 sampled pairs. |
| `eval/judge_extended_labels.py` | 10.2 KB | Pipeline script for judging extended depth-50 candidate pool. |
| `eval/labels.jsonl` | 4.5 MB | Untouched original ground-truth labels (3,299 ratings). |
| `eval/labels_extended.jsonl` | 10.2 MB | Master ground-truth dataset (7,449 ratings from `gemini-3.1-flash-lite`). |
| `eval/measure_default_e2e_latency.py`| 4.2 KB | Benchmarks end-to-end latency for shipped default configuration. |
| `eval/measure_depth_e2e_latencies.py`| 4.8 KB | Benchmarks end-to-end latency across depths 10, 15, 20, 50. |
| `eval/pooled_candidates.json` | 4.2 MB | Master candidate pool across first-stage retrieval systems. |
| `eval/queries.jsonl` | 14.8 KB | 60 easy / keyword retrieval benchmark queries. |
| `eval/queries_hard.jsonl` | 8.5 KB | 30 hard / conceptual retrieval benchmark queries. |
| `eval/README.md` | ~8 KB | Documentation, pipeline order, and file inventory. |
| `eval/rejudge_with_original_model.py`| 6.3 KB | Script that re-judged extended candidates to unify judge model provenance. |
| `eval/reproduce.sh` | 2.8 KB | Master reproduction script with determinism verification. |
| `eval/results.json` | 85.7 KB | Single programmatic source of truth for all evaluated benchmark metrics. |
| `eval/results.md` | 33.3 KB | Comprehensive evaluation report and architectural decision record. |
| `eval/run_ablation.py` | 53.0 KB | Master ablation runner and Markdown generator. |
| `eval/spot_check_blind.csv` | 103.7 KB | Blinded 120-item stratified sample for human review. |
| `eval/spot_check_key.csv` | 20.7 KB | Ground-truth key for the 120-item spot-check sample. |
| `eval/cache/candidates_scored_50.json`| 7.4 MB | Canonical pre-scored candidate cache (tracked in git). |
| `eval/cache/default_e2e_latency.json` | ~12 KB | Measured end-to-end latencies with per-query raw timings for shipped default. |
| `eval/cache/depth_latencies_fp32_192.json`| ~48 KB | Measured end-to-end latencies with per-query raw timings across depths. |
| `eval/cache/first_stage_ablation.json`| 2.7 KB | First-stage metrics and paired bootstrap significance tests. |
| `eval/cache/judge_agreement_300.json` | 174.9 KB | Detailed results of the 300-sample inter-judge agreement experiment. |
| `eval/cache/live_pipeline_eval.json` | 10.5 KB | Evaluated live pipeline primary job-level and chunk-level metrics with 95% CIs. |
| `eval/cache/results_run1.json` | 85.7 KB | Reference baseline results file for determinism checks. |
