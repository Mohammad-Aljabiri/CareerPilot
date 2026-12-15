# CareerPilot — Project Status Report

**Report Date**: 2026-12-15  
**Repository**: `D:\M7md\My_Projects\CareerPilot`  
**Git HEAD**: `699d0ec` (`master`, with uncommitted working-tree modifications and untracked files from 2026-11-23)

---

### 1. What the Project Does & How It Is Structured

* **Core Purpose**: CareerPilot is a career assistant over a 2023–2024 Kaggle LinkedIn tech/AI job postings snapshot (`6,804` cleaned jobs, `35,963` chunks), combining a deterministic query router, pandas statistical engine, BGE-M3 dense+sparse Qdrant hybrid RAG with `bge-reranker-v2-m3`, Gemini synthesis, and regex-based CV skill-gap analysis.
* **Root Files**:
  * [api.py](file:///D:/M7md/My_Projects/CareerPilot/api.py) — Thin entrypoint exporting `app` and `health_check` from `careerpilot.api`.
  * [pyproject.toml](file:///D:/M7md/My_Projects/CareerPilot/pyproject.toml), [requirements.txt](file:///D:/M7md/My_Projects/CareerPilot/requirements.txt), [pytest.ini](file:///D:/M7md/My_Projects/CareerPilot/pytest.ini) — Package metadata, partial dependency list, and pytest config (`-p no:asyncio -p no:anyio -p no:cacheprovider`).
  * [Dockerfile](file:///D:/M7md/My_Projects/CareerPilot/Dockerfile), [docker-compose.yml](file:///D:/M7md/My_Projects/CareerPilot/docker-compose.yml), [.dockerignore](file:///D:/M7md/My_Projects/CareerPilot/.dockerignore) — Multi-container definitions (`qdrant`, `backend`, `frontend`).
  * [.env](file:///D:/M7md/My_Projects/CareerPilot/.env), [.env.example](file:///D:/M7md/My_Projects/CareerPilot/.env.example), [.gitignore](file:///D:/M7md/My_Projects/CareerPilot/.gitignore), [.qdrant-initialized](file:///D:/M7md/My_Projects/CareerPilot/.qdrant-initialized), [LICENSE](file:///D:/M7md/My_Projects/CareerPilot/LICENSE) — Env config, ignore rules, Qdrant marker, MIT license.
  * [README.md](file:///D:/M7md/My_Projects/CareerPilot/README.md), [PROJECT_STATUS.md](file:///D:/M7md/My_Projects/CareerPilot/PROJECT_STATUS.md), [PROJECT_REPORT.md](file:///D:/M7md/My_Projects/CareerPilot/PROJECT_REPORT.md), [HANDOVER_REPORT.md](file:///D:/M7md/My_Projects/CareerPilot/HANDOVER_REPORT.md) — Architecture and handover docs.
* **`careerpilot/` (Core Package)**:
  * [config.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/config.py) — Loads `.env`, enforces `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` / `HF_HUB_DISABLE_TELEMETRY=1`, defines `Settings` (Qdrant, BGE-M3, reranker, Gemini defaults).
  * [api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py) — FastAPI app exposing `/health`, `/api/v1/sample` (GET/POST), `/api/v1/search`, `/api/v1/query`, `/api/v1/cv/match`, `/api/v1/cv/upload`, and `/api/v1/eval/summary`.
  * [router.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/router.py) — `TriModalRouter` regex classifier routing queries to `COUNTING_ANALYTICS`, `CV_MATCHING`, or `SEMANTIC_RETRIEVAL`.
  * [pandas_engine.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/pandas_engine.py) — `PandasAnalyticsEngine` running deterministic skill counts, remote counts, and annualized salary stats on `jobs_clean.jsonl`.
  * [chunker.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/chunker.py) — Normalizes glued headings and splits descriptions into `about`, `responsibilities`, `requirements`, `benefits`, and `general` chunks with context headers.
  * [embeddings.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/embeddings.py) — `BGEM3Embedder` wrapping `FlagEmbedding.BGEM3FlagModel` for 1024-dim dense and sparse lexical vectors.
  * [vector_store.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/vector_store.py) — `CareerPilotVectorStore` managing Qdrant server/local/`:memory:` clients, payload indexes, UUIDv5 upserts, and dense/sparse/RRF queries.
  * [reranker.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/reranker.py) — `BGEReranker` (`BAAI/bge-reranker-v2-m3`) using direct PyTorch forward passes (`FP32`, `max_length=192`) and per-job chunk deduplication.
  * [retriever.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/retriever.py) — `CareerPilotRetriever` orchestrating embedding, Qdrant RRF search, reranking, stage latency measurement, and `SourceCitation` markdown formatting.
  * [gemini_synthesizer.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/gemini_synthesizer.py) — `GeminiSynthesizer` calling Gemini REST API (`httpx`) with `ListModels` discovery, multimodal PDF OCR, and offline extractive fallback.
  * [cv_parser.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_parser.py) — `CVParser` extracting text from PDF (`pypdf`), plain text, or a multimodal LLM interface.
  * [cv_matcher.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_matcher.py) — `CVMatcher` with a 64-skill regex taxonomy (`TECHNICAL_SKILLS_TAXONOMY`), experience/role heuristics, Qdrant matching, and set-difference gap analysis.
  * [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py) — `CareerPilotEvaluator` and IR, bootstrap CI, paired bootstrap test, and job-level metric functions.
* **`knowledge-base/` (Data Pipeline, Local DB, Venv)**:
  * [prepare_jobs.py](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/prepare_jobs.py) — Filters raw [postings.csv](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/postings.csv) (516.8 MB) to cleaned tech/AI postings.
  * [chunk_jobs.py](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/chunk_jobs.py) — CLI runner writing `job_chunks.jsonl`.
  * [ingest.py](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/ingest.py) — Resumable BGE-M3 CUDA ingestion CLI (includes SQLite-to-Qdrant-server migration).
  * [verify_indexing.py](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/verify_indexing.py) — Checks Qdrant unique `job_id`s against `jobs_clean.jsonl`.
  * [run_evaluation.py](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/run_evaluation.py) — Legacy Step 8 two-phase benchmark CLI.
  * `data/` — [jobs_clean.jsonl](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/jobs_clean.jsonl) (26.7 MB), [job_chunks.jsonl](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/job_chunks.jsonl) (74.6 MB), [eval_queries.json](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/eval_queries.json), [eval_cvs.json](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/eval_cvs.json), [eval_results.json](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/eval_results.json).
  * `qdrant_db/` — Embedded SQLite Qdrant storage (148.8 MB), `.venv/` (Python 3.13.5 + PyTorch 2.6.0+cu124), and `.idea/` IDE files.
* **`eval/` (Retrieval Evaluation & Audit Suite)**:
  * Query & label data: [queries.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/queries.jsonl) (60), [queries_hard.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/queries_hard.jsonl) (30), [pooled_candidates.json](file:///D:/M7md/My_Projects/CareerPilot/eval/pooled_candidates.json) (4.2 MB), [labels.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/labels.jsonl) (3,299), [labels_extended.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/labels_extended.jsonl) (7,449), [spot_check_blind.csv](file:///D:/M7md/My_Projects/CareerPilot/eval/spot_check_blind.csv) (120), [spot_check_key.csv](file:///D:/M7md/My_Projects/CareerPilot/eval/spot_check_key.csv) (120).
  * Scripts: [generate_labels.py](file:///D:/M7md/My_Projects/CareerPilot/eval/generate_labels.py), [judge_extended_labels.py](file:///D:/M7md/My_Projects/CareerPilot/eval/judge_extended_labels.py), [judge_consistency_sample.py](file:///D:/M7md/My_Projects/CareerPilot/eval/judge_consistency_sample.py), [rejudge_with_original_model.py](file:///D:/M7md/My_Projects/CareerPilot/eval/rejudge_with_original_model.py), [generate_spot_check.py](file:///D:/M7md/My_Projects/CareerPilot/eval/generate_spot_check.py), [compute_agreement.py](file:///D:/M7md/My_Projects/CareerPilot/eval/compute_agreement.py), [build_candidate_cache.py](file:///D:/M7md/My_Projects/CareerPilot/eval/build_candidate_cache.py), [measure_default_e2e_latency.py](file:///D:/M7md/My_Projects/CareerPilot/eval/measure_default_e2e_latency.py), [measure_depth_e2e_latencies.py](file:///D:/M7md/My_Projects/CareerPilot/eval/measure_depth_e2e_latencies.py), [evaluate_live_pipeline.py](file:///D:/M7md/My_Projects/CareerPilot/eval/evaluate_live_pipeline.py), [run_ablation.py](file:///D:/M7md/My_Projects/CareerPilot/eval/run_ablation.py), [check_determinism.py](file:///D:/M7md/My_Projects/CareerPilot/eval/check_determinism.py), [reproduce.sh](file:///D:/M7md/My_Projects/CareerPilot/eval/reproduce.sh).
  * Outputs & `cache/`: [README.md](file:///D:/M7md/My_Projects/CareerPilot/eval/README.md), [results.md](file:///D:/M7md/My_Projects/CareerPilot/eval/results.md), [results.json](file:///D:/M7md/My_Projects/CareerPilot/eval/results.json), and 8 JSON cache files in `eval/cache/`.
* **`frontend/` (React 19 + TypeScript + Vite + Tailwind CSS v4)**:
  * App & client: [App.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/App.tsx), [services/api.ts](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/services/api.ts), [types.ts](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/types.ts), [index.css](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/index.css).
  * 13 components in `frontend/src/components/`: `Header`, `MarketNoticeBanner`, `EmptyState`, `ChatMessageItem`, `ChatInput`, `MarkdownRenderer`, `SourcesPanel`, `CitationCard`, `CVDropzone`, `SkillsGapVisualizer`, `MarketAnalyticsView`, `EvalModal`, `Footer`.
  * Build/infra/screenshot helpers: [Dockerfile](file:///D:/M7md/My_Projects/CareerPilot/frontend/Dockerfile), [nginx.conf](file:///D:/M7md/My_Projects/CareerPilot/frontend/nginx.conf), [vite.config.ts](file:///D:/M7md/My_Projects/CareerPilot/frontend/vite.config.ts), [vite.config.mjs](file:///D:/M7md/My_Projects/CareerPilot/frontend/vite.config.mjs), [build_custom.mjs](file:///D:/M7md/My_Projects/CareerPilot/frontend/build_custom.mjs), [capture_screenshots.mjs](file:///D:/M7md/My_Projects/CareerPilot/frontend/capture_screenshots.mjs), [capture_suite.mjs](file:///D:/M7md/My_Projects/CareerPilot/frontend/capture_suite.mjs), and compiled `dist/`.
* **`tests/`**: [conftest.py](file:///D:/M7md/My_Projects/CareerPilot/tests/conftest.py) and 9 test files (`test_api.py`, `test_chunker.py`, `test_cv_matcher.py`, `test_cv_parser.py`, `test_evaluator.py`, `test_gemini_synthesizer.py`, `test_retriever.py`, `test_router.py`, `test_vector_store.py`).
* **Local Qdrant Server Files**: `bin/qdrant.exe` (92.4 MB), `qdrant_storage/` (811.4 MB), empty `snapshots/tmp/upload/`.
* **Logs**: Not found (`*.log` files do not exist in the repository).

---

### 2. What Is Working, Partially Working, or Broken / Missing

* **Fully Working**:
  * Data cleaning and section-aware chunking (`prepare_jobs.py`, `chunker.py`, `chunk_jobs.py`).
  * BGE-M3 dense+sparse embedding (`embeddings.py`), Qdrant hybrid RRF + payload filtering (`vector_store.py`), BGE-Reranker-v2-m3 FP32 scoring (`reranker.py`), and `CareerPilotRetriever` (`retriever.py`).
  * `CVParser` for `.pdf` (`pypdf`), `.txt`, `.md`, and raw strings; `CVMatcher` for 64-skill regex extraction and gap calculation.
  * `GeminiSynthesizer` REST integration (`ListModels` fallback, multimodal PDF transcription, offline extractive fallback).
  * Phase 1 retrieval evaluation & reproducibility pipeline (`eval/run_ablation.py`, `eval/evaluate_live_pipeline.py`, `eval/check_determinism.py`).
  * Backend pytest suite: **59/59 passed in 57.02s** (API and Gemini tests use mocks).
  * Frontend TypeScript check (`npx tsc --noEmit` exited 0) and `oxlint` (0 errors, 9 warnings).
* **Partially Working**:
  * **Embedded Qdrant index coverage**: `knowledge-base/qdrant_db` (active default when `QDRANT_URL` is unset) holds **12,000 points / 2,350 unique jobs**, not all `35,963` chunks / `6,804` jobs (`verify_indexing.py` fails against it). A separate 811.4 MB `qdrant_storage/` exists for `bin/qdrant.exe` server mode, which is disabled in `.env`.
  * **Multi-skill / comparison analytics**: [pandas_engine.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/pandas_engine.py#L197-L209) returns on the *first* matched skill in `TECHNICAL_SKILLS_TAXONOMY`, so multi-skill preset buttons in [MarketAnalyticsView.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/MarketAnalyticsView.tsx#L9-L46) (`"Docker, Kubernetes, or AWS"`, `"Python vs TypeScript"`, `"PyTorch, TensorFlow, or LangChain"`) only count one skill (`Python` or `Docker` or `PyTorch`).
  * **Empty-state analytics card routing**: [EmptyState.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/EmptyState.tsx#L32-L37) runs `"Most requested tools in data roles"`, which matches none of `TriModalRouter.COUNTING_PATTERNS` and routes to `SEMANTIC_RETRIEVAL` instead of `PandasAnalyticsEngine`.
  * **CV text pasted in Chat tab**: [api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py#L268-L286) returns `data={"matches": ...}` for `QueryIntent.CV_MATCHING`, while [App.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/App.tsx#L121-L130) stores `analyticsData: res.data` and never sets `cvReport`, so `SkillsGapVisualizer` only renders from the dedicated Resume tab.
  * **Eval summary legacy field mapping**: [api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py#L457) assigns `mean_recall_at_5` from `rerank_system["recall_at_5"]`, which [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L1022) sets to `mean_recall_at_20_lenient`.
* **Broken or Missing**:
  * **DOCX resume parsing**: [CVDropzone.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/CVDropzone.tsx#L118), [api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py#L341), and [router.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/router.py#L87) advertise `.docx` support, but `python-docx` is not installed/used; [api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py#L390-L391) decodes `.docx` ZIP bytes via `content.decode("utf-8", errors="ignore")`.
  * **Containerized Docker build/run**: [requirements.txt](file:///D:/M7md/My_Projects/CareerPilot/requirements.txt) and [pyproject.toml](file:///D:/M7md/My_Projects/CareerPilot/pyproject.toml) omit `torch`, `FlagEmbedding`, `transformers`, `qdrant-client`, `pandas`, `numpy`, and `tqdm`; [Dockerfile](file:///D:/M7md/My_Projects/CareerPilot/Dockerfile#L25-L26) sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` without copying or mounting HF model weights; [docker-compose.yml](file:///D:/M7md/My_Projects/CareerPilot/docker-compose.yml) mounts an empty named `qdrant_storage` volume (not `./qdrant_storage`), passes no `GEMINI_API_KEY`, and runs no ingestion.
  * **Phase 2 CV evaluation**: Marked `pending_re_evaluation` in [eval/results.json](file:///D:/M7md/My_Projects/CareerPilot/eval/results.json) and [eval/results.md](file:///D:/M7md/My_Projects/CareerPilot/eval/results.md).
  * **Human validation annotations**: [spot_check_blind.csv](file:///D:/M7md/My_Projects/CareerPilot/eval/spot_check_blind.csv) has 120 empty `human_label` rows; [compute_agreement.py](file:///D:/M7md/My_Projects/CareerPilot/eval/compute_agreement.py#L182-L188) exits with code 1.
  * **Frontend test suite**: Not found.
  * **`BAAI/bge-reranker-base` benchmark**: Not run (weights absent from local HF cache; offline environment).

---

### 3. Completed Work, Evals, Experiments & Observed Numbers

* **Corpus & Chunking**:
  * Raw `postings.csv` (516.8 MB) → **6,804** cleaned jobs ([jobs_clean.jsonl](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/jobs_clean.jsonl), 26.7 MB) → **35,963** chunks ([job_chunks.jsonl](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/job_chunks.jsonl), 74.6 MB; avg **5.29** chunks/job; min 16, median 502, max 1,719 chars; 15.67s in `PROJECT_STATUS.md`).
  * Sections (`PROJECT_STATUS.md`): Requirements **12,209** (33.9%), About **10,476** (29.1%), Benefits **6,671** (18.5%), Responsibilities **6,036** (16.8%), General **571** (1.6%).
  * Embedded `knowledge-base/qdrant_db` `storage.sqlite`: **12,000** points, **2,350** unique `job_id`s (148.8 MB).
* **Evaluation Dataset & Judge Consistency Audit** ([eval/results.md](file:///D:/M7md/My_Projects/CareerPilot/eval/results.md), [judge_agreement_300.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/judge_agreement_300.json)):
  * **90 queries** (60 Easy + 30 Hard) and **7,449** pooled depth-50 ratings in [labels_extended.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/labels_extended.jsonl) (expanded from 3,299 in [labels.jsonl](file:///D:/M7md/My_Projects/CareerPilot/eval/labels.jsonl)).
  * **300-pair inter-judge audit** (seed 42, `gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite`): **72.00%** exact agreement, quadratic weighted $\kappa_w = \mathbf{0.6815}$, linear weighted $\kappa = 0.6029$, unweighted $\kappa = 0.5424$. Re-judged all 1,395 extended entries with `gemini-3.1-flash-lite` (100% single-judge provenance).
  * **Zero-strict queries excluded from strict metrics**: 5 queries (`q23`, `q36`, `q57`, `h23`, `h26`, 5.56%) have zero score-2 targets ($N=85$ Combined, $N=57$ Easy, $N=28$ Hard).
* **Primary Job-Level Live Pipeline Eval** ([live_pipeline_eval.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/live_pipeline_eval.json), `top_k=10`, `prefetch=15`, `max_chunks_per_job=1`):
  * **Combined (90)**: Shipped Default Job nDCG@10 = **0.5745** `[0.5404, 0.6079]` vs Hybrid RRF **0.5250** `[0.4875, 0.5627]` ($\Delta=+0.0495, p=0.0000$); Job Strict P@5 = **44.0%** vs **35.1%** ($\Delta=+0.0894, p=0.0000$); Job Lenient P@5 = **84.4%** vs **76.7%** ($\Delta=+0.0778, p=0.0000$). Chunk Secondary: nDCG@10 **0.5371** vs **0.4584**, Strict P@5 **38.1%** vs **27.5%**, Lenient P@5 **84.0%** vs **73.3%**.
  * **Easy (60)**: Shipped Default Job nDCG@10 = **0.5915** vs **0.5547** ($p=0.0045$); Strict P@5 = **51.6%** vs **42.1%** ($p=0.0012$); Lenient P@5 = **90.3%** vs **85.0%** ($p=0.0140$).
  * **Hard (30)**: Shipped Default Job nDCG@10 = **0.5406** vs **0.4657** ($p=0.0030$); Strict P@5 = **28.6%** vs **20.7%** ($p=0.0091$); Lenient P@5 = **72.7%** vs **60.0%** ($p=0.0035$).
* **Secondary Chunk-Level Ablation (Combined, 90 queries, [eval/results.json](file:///D:/M7md/My_Projects/CareerPilot/eval/results.json))**:
  * **Dense-only**: Len/Str P@5 `66.9% / 22.8%`, nDCG@5 `0.4019`, nDCG@10 `0.3929` `[0.354, 0.431]`, Strict MRR `0.4430`, Strict Recall@20 `25.9%`, Unjudged@10 `0.0%`, p50/p95 `144.5 / 153.3 ms`.
  * **Sparse-only**: Len/Str P@5 `72.2% / 29.6%`, nDCG@5 `0.4776`, nDCG@10 `0.4782` `[0.435, 0.519]`, Strict MRR `0.5301`, Strict Recall@20 `38.0%`, Unjudged@10 `0.0%`, p50/p95 `467.6 / 486.8 ms`.
  * **Hybrid RRF**: Len/Str P@5 `73.3% / 29.6%`, nDCG@5 `0.4747`, nDCG@10 `0.4678` `[0.431, 0.508]`, Strict MRR `0.5312`, Strict Recall@20 `36.5%`, Unjudged@10 `0.0%`, p50/p95 `519.5 / 519.5 ms`.
  * **Hybrid + Reranker (Depth 15, FP32, len=192)**: Len/Str P@5 `84.9% / 39.5%`, nDCG@5 `0.5968`, nDCG@10 `0.5499` `[0.513, 0.584]`, Strict MRR `0.6796`, Strict Recall@20 `32.0%`, Unjudged@10 `0.0%`, p50/p95 `1144.0 / 1176.3 ms`.
  * **Paired Bootstrap (Combined, 10,000 resamples, seed 42)**: Hybrid+Reranker vs Hybrid RRF is significant ($\Delta$ nDCG@10 `+0.0821`, $p=0.0000$; $\Delta$ Strict MRR `+0.1484`, $p=0.0012$; $\Delta$ Strict P@5 `+0.0988`, $p=0.0002$); Hybrid RRF vs Sparse-only is not significant ($\Delta$ nDCG@10 `-0.0104`, $p=0.3092$).
* **Extra Ablations & Hardware Latency (GTX 1660 SUPER)**:
  * **RRF Weighting (Sparse:Dense)**: 1:1 (`0.4582` nDCG@10, `0.5086` Strict MRR, `514.1 ms` p50), 2:1 (`0.4696`, `0.5267`, `512.0 ms`), 3:1 (`0.4744`, `0.5247`, `512.1 ms`).
  * **Depth Ablation (Combined, [results.md](file:///D:/M7md/My_Projects/CareerPilot/eval/results.md))**: Depth 10 (`0.5079` nDCG@10, `0.6756` Strict MRR), Depth 15 (`0.5499`, `0.6796`), Depth 20 (`0.5624`, `0.6640`), Depth 50 (`0.5771`, `0.6810`).
  * **First-Stage at Depth 15** ([first_stage_ablation.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/first_stage_ablation.json)): Dense->Rerank (`0.4483` nDCG@10), Sparse->Rerank (`0.5402`), Hybrid->Rerank (`0.5499`); Sparse->Rerank vs Hybrid->Rerank difference not significant ($\Delta=-0.0097, p=0.4558$).
  * **Reranker Precision / Length / Batch Tuning** ([candidates_scored_50.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/candidates_scored_50.json)): FP16 len=256 (`3.3 pairs/s`, `5906.4 ms` p50, `0.5599` nDCG@10), FP32 len=256 (`14.9 pairs/s`, `1342.3 ms`, `0.5597`), FP32 len=192 (`21.6 pairs/s`, `925.9 ms`, `0.5624`). Batch sizes 16/32/64 at len=192: `12.9` / `13.6` / `14.0 pairs/s`.
  * **Query-Adaptive Routing (in-sample)**: Saves `51.1%` reranker calls (44/90) at Combined nDCG@10 `0.5169` vs Always-Rerank `0.5499`.
  * **Default E2E Latency** ([default_e2e_latency.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/default_e2e_latency.json), 90 queries, 3 warmups): mean `1138.63 ms`, p50 `1144.03 ms`, p95 `1176.35 ms` (encoding `86.04 ms`, search `416.37 ms`, rerank `636.10 ms`).
  * **Depth E2E Latencies** ([depth_latencies_fp32_192.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/depth_latencies_fp32_192.json)): Depth 10 (`953.9 / 1076.2 ms`), Depth 15 (`1168.5 / 1292.3 ms`), Depth 20 (`1384.9 / 1513.8 ms`), Depth 50 (`2787.4 / 2981.8 ms`).
  * **Live vs Cache Agreement** ([live_vs_cache_comparison.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/live_vs_cache_comparison.json)): `96.22%` to `99.33%` top-10 intersection under matched dedup/prefetch.
  * **Determinism & Unit Tests**: [check_determinism.py](file:///D:/M7md/My_Projects/CareerPilot/eval/check_determinism.py) passed (`1,566 / 1,566` identical metrics between `results_run1.json` and `results.json`); `pytest tests/` passed `59 / 59` in `57.02s`.
* **Legacy Step 8 Numbers (Superseded / Pre-Audit, still in older docs)**:
  * `README.md` / `PROJECT_STATUS.md`: 20 queries (`94.0%` P@5, `100.0%` Recall@5, `0.975` MRR, `95.0%` uplift) and 20 synthetic CVs (`98.5%` F1, `90.8%` mean fit), superseded by the 90-query Phase 1 eval and `pending_re_evaluation` for Phase 2.

---

### 4. Unfinished Work: TODOs, Stubs, Dead Code, Test Gaps, Undocumented Parts

* **TODOs / Stubs**:
  * No `TODO`, `FIXME`, or `NotImplementedError` markers found.
  * `CVParser.parse_with_multimodal()` ([cv_parser.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_parser.py#L155-L190)) returns a placeholder notice string when `llm_client=None` and is not called anywhere outside `tests/test_cv_parser.py` (`api.py` calls `GeminiSynthesizer.transcribe_pdf_multimodal()` instead).
* **Dead / Unreachable / Unused Code**:
  * Unreachable duplicate `return RetrievalAblationReport(...)` in [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L1197-L1203) directly after `return` on lines 1185–1195.
  * Legacy `evaluate_retrieval` and `evaluate_cv_matching` in [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L473-L710) are unused by `eval/` (used only by `knowledge-base/run_evaluation.py` and unit tests).
  * `classify_query` in [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L344-L357) is experimental and not wired into `retriever.py` or `api.py`.
  * `oxlint` reports 9 warnings: unused `MessageSquare`, `FileCheck`, `BarChart3`, `Search` in [App.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/App.tsx#L2-L7); unused `Zap`, `Target`, `ArrowUpRight`, `totalQueries` plus `react/set-state-in-effect` in [EvalModal.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/EvalModal.tsx#L2-L43).
  * [CitationCard.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/CitationCard.tsx#L116) reads `citation.excerpt` and [SourcesPanel.tsx](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/components/SourcesPanel.tsx#L56) reads `cite.id`, neither of which exists on `SourceCitation` in [types.ts](file:///D:/M7md/My_Projects/CareerPilot/frontend/src/types.ts#L8-L21).
* **Metric & Script Bugs**:
  * [evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L1319-L1324) hardcodes `depth_latencies` (`940.0`, `1144.03`, `1374.8`, `2768.7` p50), mismatching [depth_latencies_fp32_192.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/depth_latencies_fp32_192.json) (`953.9`, `1168.5`, `1384.9`, `2787.4` p50).
  * [run_ablation.py](file:///D:/M7md/My_Projects/CareerPilot/eval/run_ablation.py#L1268) writes `"Hybrid RRF (1:1) achieves 0.4897 nDCG@10 at ~518 ms p50"`, which does not match measured `rrf_weight_1_1` (`0.4582` at `514.1 ms`).
  * `rrf_weight_*`, `reranker_speedups`, and `query_adaptive` in `evaluator.py` average `mrr_strict` and `p5_strict` over all 90/60/30 queries instead of $N=85/57/28$, producing `0.6419` MRR for `always_rerank` vs `0.6796` in the main table.
  * `evaluate_job_level_metrics()` ([evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py#L1715-L1717)) computes `job_p5_strict` without excluding the 5 zero-strict queries (unlike `eval/evaluate_live_pipeline.py`).
  * `eval/run_ablation.py --render-only` ([line 1382](file:///D:/M7md/My_Projects/CareerPilot/eval/run_ablation.py#L1381-L1386)) passes only `queries.jsonl` (60 queries) if `live_pipeline_eval.json` is absent.
* **Missing / Failing Tests**:
  * No failing backend tests (`59/59` pass), but no tests exist for `.docx` upload, `GeminiSynthesizer.transcribe_pdf_multimodal()`, `knowledge-base/` scripts, `eval/` scripts, or `frontend/`.
  * `test_api.py` and `test_gemini_synthesizer.py` use `MagicMock` / `patch` rather than live server or Qdrant requests.
* **Documentation Drift & Undocumented Parts**:
  * `README.md`, `PROJECT_STATUS.md`, `PROJECT_REPORT.md`, and `HANDOVER_REPORT.md` reference stale test counts (`37`, `45`, `53`) and pre-audit 20-query/20-CV numbers.
  * `Footer.tsx` and `HANDOVER_REPORT.md` state `12,000` indexed chunks, whereas `eval/README.md` and `eval/results.md` claim `35,963` chunks in `knowledge-base/qdrant_db` (which actually holds `12,000` points).
  * `eval/evaluate_live_pipeline.py`, `eval/cache/live_pipeline_candidates.json`, and `eval/cache/live_vs_cache_comparison.json` are not documented in `eval/README.md`.
  * `frontend/build_custom.mjs`, `frontend/capture_screenshots.mjs`, and `frontend/capture_suite.mjs` are undocumented scripts containing hardcoded paths to `C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/...`.

---

### 5. Setup & Run State, Requirements, Secrets & Risks

* **Clean Clone Run State**: **Does not run out of the box from a clean clone**:
  * `requirements.txt` and `pyproject.toml` omit core runtime packages (`torch`, `FlagEmbedding`, `transformers`, `qdrant-client`, `pandas`, `numpy`, `tqdm`, `scikit-learn`).
  * `knowledge-base/postings.csv`, `knowledge-base/qdrant_db/`, `qdrant_storage/`, `bin/qdrant.exe`, and `.env` are gitignored and absent in a fresh clone.
  * `careerpilot/config.py` defaults `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, failing unless `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` are already cached locally.
  * `Dockerfile` / `docker-compose.yml` fail cleanly on build/run due to missing Python deps, offline HF flags with no model cache, unpopulated named `qdrant_storage` volume, and no `GEMINI_API_KEY` passthrough.
* **Local Environment Requirements**:
  * Existing local setup runs via `knowledge-base\.venv\Scripts\python.exe` (Python `3.13.5`, `torch 2.6.0+cu124`, `FlagEmbedding 1.4.2`, `qdrant-client 1.20.0`, `fastapi 0.165.0`, `pandas 3.1.1`) + `frontend/` (`Node` + `Vite 8.3.6` + `React 19.3.1`).
  * Env vars in [config.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/config.py) / [.env.example](file:///D:/M7md/My_Projects/CareerPilot/.env.example): `HOST`, `PORT`, `ENVIRONMENT`, `CORS_ORIGINS`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GEMINI_MODEL` (default `gemini-3.8-flash`), `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `RERANK_TOP_K` (`5`), `RERANK_PREFETCH_LIMIT` (`15`), `RERANK_MAX_CHUNKS_PER_JOB` (`1`), `RERANK_USE_FP16` (`false`), `RERANK_MAX_LENGTH` (`192`), `RERANK_MIN_SCORE`, `QDRANT_PATH`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME` (`career_pilot_jobs`).
  * Frontend env var in [frontend/.env.example](file:///D:/M7md/My_Projects/CareerPilot/frontend/.env.example): `VITE_API_URL` (defaults to `http://127.0.0.1:8000` in `frontend/src/services/api.ts`).
* **Secrets & Risks**:
  * **Active API key on disk**: [.env](file:///D:/M7md/My_Projects/CareerPilot/.env) contains a live `GEMINI_API_KEY` (39 chars) and `GEMINI_MODEL` (21 chars). It is gitignored and not committed.
  * **Embedded SQLite lock contention**: When `QDRANT_URL` is unset (current `.env` state), `QdrantClient(path="knowledge-base/qdrant_db")` creates an exclusive `.lock`, blocking concurrent access between the API server and ingestion/eval scripts.
  * **Partial embedded index vs full server storage**: Embedded `knowledge-base/qdrant_db` has only `12,000 / 35,963` chunks (`2,350 / 6,804` jobs), while `qdrant_storage/` (811.4 MB) sits unused unless `bin/qdrant.exe` is started and `QDRANT_URL` is enabled.
  * **No API auth or upload size cap**: `careerpilot/api.py` has no authentication/rate limiting and reads entire uploaded CV files into memory (`file.file.read()`).

---

### 6. Git History Summary & Where the Last Session Stopped

* **Committed History (3 commits on `master`, all on Nov 22, 2026)**:
  * `8f0c7ef` (`2026-11-22 15:09:33 +0300`) — `eval integrity audit`: Initialized repo snapshot with `careerpilot/`, `frontend/`, `knowledge-base/`, `tests/`, docs, and initial 90-query eval.
  * `f7eddfa` (`2026-11-22 21:05:35 +0300`) — `retrieval eval complete before cleanup`: Added depth-50 judging (`labels_extended.jsonl`), 300-pair judge consistency audit (`judge_agreement_300.json`), `candidates_scored_50.json`, latency scripts, `EvalModal.tsx` updates, and temporary audit scripts.
  * `699d0ec` (`2026-11-22 22:06:03 +0300`) — `eval cleanup, raw latency timings, README`: Removed 10 one-off/redundant scripts & `unjudged_candidates.json`, added `eval/README.md`, `eval/reproduce.sh`, `first_stage_ablation.json`, `spot_check_blind.csv`/`key.csv`, and raw latency timings.
* **Uncommitted Changes (Where the Last Session Stopped, Nov 23, 2026)**:
  * **Modified (13 files)**:
    * [careerpilot/config.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/config.py), [careerpilot/retriever.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/retriever.py), [careerpilot/api.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py): Centralized `rerank_max_chunks_per_job=1` in `Settings`, wired `Settings` defaults into `CareerPilotRetriever` and `SearchRequest`/`UnifiedQueryRequest`, and added `stage_latency` to `RetrievalResponse`.
    * [careerpilot/evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py), [tests/test_evaluator.py](file:///D:/M7md/My_Projects/CareerPilot/tests/test_evaluator.py): Changed `compute_mrr()` empty-target return from `1.0` to `0.0`, excluded the 5 zero-strict queries from strict metrics ($N=85$), updated `hybrid_rrf` to use `[:20]` instead of `[:10]`, read `default_e2e_latency.json` raw timings, and added `evaluate_job_level_metrics()`.
    * [eval/measure_default_e2e_latency.py](file:///D:/M7md/My_Projects/CareerPilot/eval/measure_default_e2e_latency.py), [eval/cache/default_e2e_latency.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/default_e2e_latency.json): Updated to call `retriever.retrieve()` directly with production defaults (`prefetch=15, top_k=5, max_chunks_per_job=1`).
    * [eval/run_ablation.py](file:///D:/M7md/My_Projects/CareerPilot/eval/run_ablation.py), [eval/README.md](file:///D:/M7md/My_Projects/CareerPilot/eval/README.md), [eval/results.md](file:///D:/M7md/My_Projects/CareerPilot/eval/results.md), [eval/results.json](file:///D:/M7md/My_Projects/CareerPilot/eval/results.json), [eval/cache/results_run1.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/results_run1.json), [knowledge-base/data/eval_results.json](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/eval_results.json): Re-ran ablation and regenerated reports (`2026-11-23 14:45:06 UTC`) incorporating job-level live metrics and zero-strict exclusion.
  * **Untracked (4 files)**:
    * [eval/evaluate_live_pipeline.py](file:///D:/M7md/My_Projects/CareerPilot/eval/evaluate_live_pipeline.py), [eval/cache/live_pipeline_candidates.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/live_pipeline_candidates.json), [eval/cache/live_pipeline_eval.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/live_pipeline_eval.json), [eval/cache/live_vs_cache_comparison.json](file:///D:/M7md/My_Projects/CareerPilot/eval/cache/live_vs_cache_comparison.json) — Live end-to-end vs cached candidate comparison and job-level evaluation.

---

### 7. Overall Project Summary

* **Core Engine & Retrieval Evaluation**: The Python retrieval, chunking, pandas analytics, CV skill-gap matching, FastAPI endpoints, React UI, and Phase 1 retrieval benchmark (90 queries, 7,449 unified single-judge labels, deterministic reproducibility, 59/59 backend tests passing) are implemented and verified locally.
* **Remaining Gaps**: Uncommitted Nov 23 retrieval-hardening changes sit on top of `699d0ec`; Phase 2 CV evaluation and human spot-check validation remain pending; embedded `knowledge-base/qdrant_db` only holds 12,000 of 35,963 chunks; `.docx` upload parsing, several UI/analytics edge cases, frontend tests, and clean-clone/Docker packaging are incomplete or broken.
