# CareerPilot

[![CI](https://github.com/Mohammad-Aljabiri/CareerPilot/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

**CareerPilot** is a tri-modal tech job intelligence and career assistant built with FastAPI, React/TypeScript, Qdrant, `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, and Gemini.

---

## Architecture & Dataset

- **Dataset**: Kaggle *"LinkedIn Job Postings (2023–2024)"* (`arshkon`), filtered and cleaned to **6,804** tech/AI postings (`knowledge-base/data/jobs_clean.jsonl`) and partitioned into **35,963** section-aware chunks (`knowledge-base/data/job_chunks.jsonl`).
- **Vector Index**:
  - **Full Server Index (Recommended / Default in `.env.example`)**: `QDRANT_URL=http://127.0.0.1:6333` backed by `qdrant_storage/` (**35,963 chunks / 6,804 unique jobs**).
  - **Partial Embedded Snapshot (`knowledge-base/qdrant_db`)**: Fallback when `QDRANT_URL` is unset (**12,000 chunks / 2,350 unique jobs**).

```text
User Query / CV Upload
        │
        ▼
 [TriModalRouter (LLM Tool Calling)]
   ├── Counting / Comparison / Top-Tools ──▶ PandasAnalyticsEngine (6,804 jobs, zero-hallucination)
   ├── Qualitative Job Search            ──▶ CareerPilotRetriever (3:1 RRF + BGE-Reranker-v2-m3) + GeminiSynthesizer
   └── CV Text / PDF / TXT / MD Upload   ──▶ CVParser + CVMatcher (64-skill taxonomy + gap analysis)
```

### Core Components

- **Query Router (`careerpilot/router.py`)**: Gemini native tool calling (`count_jobs`, `salary_stats`, `top_skills`, `compare_skills`, `search_jobs`, `match_cv` with required `has_resume_text`) with strict Pydantic validation, multi-tool and mixed analytics+search support, match-any multi-location filters, and inferred-filter relaxation (`careerpilot/api.py`). Offline or on LLM failure, skips inferred filters and runs plain hybrid search + reranker while preserving explicit user filters.
- **Deterministic Analytics (`careerpilot/pandas_engine.py`)**: Composable Pandas filtering (`skills`, `roles`, `location`, `remote_allowed`, `experience_level`) computing single-skill counts, multi-skill/comparison counts (e.g., `Docker, Kubernetes, or AWS`), role-filtered top tools (e.g., `Most requested tools in data roles`), remote ratios, and annualized salary stats (normalizing hourly/monthly/weekly rates and excluding anomalous rates) over `jobs_clean.jsonl`.
- **Hybrid RAG & Reranker (`careerpilot/retriever.py`, `careerpilot/reranker.py`, `careerpilot/vector_store.py`)**: `BAAI/bge-m3` 1024-d dense + sparse lexical retrieval with **3:1 Sparse:Dense Qdrant RRF fusion**, followed by `BAAI/bge-reranker-v2-m3` (auto-FP16 gated on CUDA SM >= 8.0, `torch.float32` on SM < 8.0 or CPU, `max_length=192`, `prefetch_limit=15`, `max_chunks_per_job=1`, `top_k=5`) and Gemini synthesis (`careerpilot/gemini_synthesizer.py`) with plain offline citation-snippet fallback.
- **CV Parser & Matcher (`careerpilot/cv_parser.py`, `careerpilot/cv_matcher.py`)**: Supports `.pdf` (`pypdf` + optional Gemini vision OCR fallback), `.txt`, `.md`, and pasted CV text in both the Resume tab and Chat tab (`MAX_CV_UPLOAD_MB=10`; `.docx` not supported). Online, extracts full-length profiles via Gemini structured JSON (`max_output_tokens=4096`, `MAX_TOKENS` detection), normalizes extracted skills to canonical names before job matching, and ranks a 25-job pool using full CV embeddings (`CV_EMBED_MAX_LENGTH=2048`), relevance × seniority factor, and shrinkage-calibrated fit `matched / (required + 2)` (displaying plain `matched / required` % in the UI). Offline, skips LLM extraction/gap scoring and reranks using a compact `extract_skills()` query while keeping explicit user filters.
- **Frontend (`frontend/`)**: React 19 + TypeScript + Vite + Tailwind CSS v4 with interactive citation chips, skills-gap visualizer, analytics presets, and evaluation modal reading live metrics from `/api/v1/eval/summary` and `/health`.

---

## Retrieval & CV Benchmarks (Full 35,963-Chunk Index)

Evaluated via `eval/run.py` against the full Qdrant server (`35,963` chunks, `6,804` jobs) on **90 queries** (60 Easy, 30 Hard), with **9,050** total `gemini-3.1-flash-lite` ratings in `eval/data/labels_extended.jsonl` (`0.0%` Unjudged@10 across all splits).

### 1. Live Production Pipeline (Job-Level Primary, `3:1 RRF + max_length=192`, `top_k=10`, `prefetch=15`, `max_chunks_per_job=1`)

| Split | Pipeline | Job nDCG@10 (95% CI) | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Combined (`90`, $N_{\text{strict}}=86$) | Hybrid RRF (1:1 Baseline) | 0.5783 [0.5383, 0.6180] | 39.5% [0.3349, 0.4581] | 82.0% [0.7644, 0.8711] | 0.0% |
| Combined (`90`, $N_{\text{strict}}=86$) | **Hybrid + Reranker (3:1, len=192)** | **0.6049** [0.5636, 0.6463] ($p=0.0547$) | **47.9%** [0.4116, 0.5465] ($p=0.0003$) | **87.3%** [0.8289, 0.9133] ($p=0.0055$) | **0.0%** |
| Easy (`60`, $N_{\text{strict}}=57$) | Hybrid RRF (1:1 Baseline) | 0.6595 [0.6237, 0.6954] | 48.8% [0.4175, 0.5614] | 91.0% [0.8600, 0.9533] | 0.0% |
| Easy (`60`, $N_{\text{strict}}=57$) | **Hybrid + Reranker (3:1, len=192)** | **0.6762** [0.6334, 0.7188] ($p=0.2635$) | **59.0%** [0.5123, 0.6667] ($p=0.0005$) | **95.0%** [0.9133, 0.9800] ($p=0.0230$) | **0.0%** |
| Hard (`30`, $N_{\text{strict}}=29$) | Hybrid RRF (1:1 Baseline) | 0.4158 [0.3536, 0.4838] | 21.4% [0.1310, 0.2966] | 64.0% [0.5400, 0.7333] | 0.0% |
| Hard (`30`, $N_{\text{strict}}=29$) | **Hybrid + Reranker (3:1, len=192)** | **0.4625** [0.3996, 0.5254] ($p=0.1053$) | **26.2%** [0.1724, 0.3517] ($p=0.2479$) | **72.0%** [0.6267, 0.8067] ($p=0.0780$) | **0.0%** |

### 2. Chunk-Level Architecture Ablation (Combined, `N=90`, $N_{\text{strict}}=86$)

| System | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI) | Strict MRR | Strict Recall@20 | Unjudged@10 | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense-only (`BGE-M3`) | 70.7% / 22.8% | 0.4185 | 0.4122 [0.371, 0.455] | 0.4927 | 23.8% | 0.0% | 112.6 / 123.0 |
| Sparse-only (`BGE-M3`) | 78.0% / 35.8% | 0.5172 | 0.4940 [0.450, 0.539] | 0.5409 | 39.7% | 0.0% | 106.7 / 122.1 |
| Hybrid RRF (`1:1`) | 78.0% / 31.9% | 0.4957 | 0.4884 [0.448, 0.531] | 0.5766 | 35.9% | 0.0% | 109.5 / 120.9 |
| **Hybrid + Reranker (3:1, Depth 15, FP32, len=192)** | **87.3% / 44.2%** | **0.6195** | **0.5799** [0.540, 0.623] | **0.6685** | 30.9% | **0.0%** | **753.5 / 767.0** |

- **Measured End-to-End Latency** (`cuda`, `torch.float32`, `max_length=192`, GTX 1660 SUPER, 3 warmups, 90 queries): p50 **753.52 ms** / p95 **767.01 ms** / mean **748.83 ms** (encoding **84.76 ms**, Qdrant search **18.58 ms**, GPU rerank **645.36 ms**).
- **Live Pipeline Latency Delta vs. 1:1 Hybrid RRF Baseline**: `753.52 ms` vs. `110.22 ms` (`+643.30 ms` p50), `767.01 ms` vs. `124.21 ms` (`+642.80 ms` p95).

### 3. Phase 2 CV Matching Benchmark (25 Synthetic Profiles, Production Parity)

Evaluated end-to-end with `BGEReranker` (`cuda`, `torch.float32`, `reranker_max_length=192`) against the 35,963-chunk server index (`2026-12-23 18:53:56 UTC`). The 25-CV suite (`eval/data/synthetic_cvs.jsonl`) is a **synthetic regression benchmark** across 9 role tracks (including 5 entry-level profiles); `Skill Extraction (P / R / F1)` measures canonical 64-skill taxonomy extraction as a sanity check and is distinct from real-world candidate generalization.

| Metric | Value | Details |
| :--- | :---: | :--- |
| **Role Hit@5** | **100.0%** | 25 / 25 synthetic CVs |
| **Skill Extraction (P / R / F1)** | **95.0%** | `P=95.4%`, `R=94.6%` (canonical taxonomy sanity check) |
| **Zero-Skill Leak Rate** | **0.0%** | `0/1` zero-skill top-5 matches > 0% fit |
| **Forbidden Role Bias Rate** | **0.0%** | `0/18` non-AI CVs triggered AI-role bias |
| **Seniority Mismatch@5** | **0.0%** | `0/25` senior top-5 roles for 5 entry-level CVs |
| **Mean Match Latency** | **4,571.6 ms** | `p50=3,385.4 ms`, `p95=12,862.4 ms` |

<details>
<summary>Track-by-track CV benchmark breakdown (9 tracks, 25 synthetic CVs)</summary>

| Track | CVs | Role Hit@5 | Mean Skill F1 | Forbidden Bias Rate |
| :--- | :---: | :---: | :---: | :---: |
| AI/ML Engineer | 4 | 100.0% | 97.4% | 0.0% |
| Data Scientist | 3 | 100.0% | 100.0% | 0.0% |
| Backend Python | 4 | 100.0% | 100.0% | 0.0% |
| Frontend React | 3 | 100.0% | 95.2% | 0.0% |
| DevOps/Cloud | 2 | 100.0% | 100.0% | 0.0% |
| Data Engineer | 3 | 100.0% | 100.0% | 0.0% |
| QA | 2 | 100.0% | 100.0% | 0.0% |
| Security | 2 | 100.0% | 100.0% | 0.0% |
| Product/Non-tech | 2 | 100.0% | 50.0% | 0.0% |

</details>

---

## Engineering Trade-offs

- **Weighted 3:1 Sparse:Dense RRF vs. 1:1 Baseline**: Shifting Qdrant RRF weights from `1:1` to `3:1` Sparse:Dense lifted live Job nDCG@10 from `0.5986` (prior `1:1 → Rerank` run) to `0.6049` and Depth-15 Chunk nDCG@10 from `0.5659` (`1:1 -> Rerank`) to `0.5799` (and unreranked Hybrid RRF Chunk nDCG@10 from `0.4884` to `0.5103`) because keyword-dense tech job postings reward exact lexical precision on frameworks, languages, and titles.
- **Reranker `max_length=192` vs. `384` Ablation**: From a separate prior ablation run (not included in the latest `eval/results.md`), increasing cross-encoder `max_length` from `192` to `384` more than doubled retrieval p50 latency from `753.52 ms` to `1,610.76 ms` (and pre-LLM-extraction CV matching mean latency from `1,569.1 ms` to `2,720.3 ms`; the current LLM-extracted `max_length=192` CV mean latency is `4,571.6 ms`), while *lowering* Job nDCG@10 from `0.6049` to `0.5919` and CV Role Hit@5 from `100.0%` to `95.0%` because longer windows pull in trailing company/EEO boilerplate.
- **Auto-FP16 Gated on CUDA Compute Capability >= 8.0**: `BGEReranker` (`careerpilot/reranker.py`) enables FP16 automatically only on Ampere+ GPUs (`SM >= 8.0`) and stays in `torch.float32` on older CUDA architectures or CPU, avoiding a measured **5.33x FP16 slowdown** on the GTX 1660 SUPER (Turing / SM 7.5) caused by the absence of FP16 Tensor Cores.
- **Gemini Tool Calling, Explicit-Only Offline Fallback & Filter Relaxation**: `TriModalRouter` (`careerpilot/router.py`) uses Gemini native function calling to dispatch single or multiple analytics tools (`PandasAnalyticsEngine`), `match_cv`, and `search_jobs` (including mixed analytics + search and match-any `locations`). When offline or if Gemini fails/returns invalid args, inferred filters are skipped and plain hybrid search + reranker runs with explicit user filters preserved; online, `careerpilot/api.py` relaxes inferred filters if overly strict phrasing yields zero Qdrant matches.

### Known Limitations

1. **Relevance labels are LLM-judged, not human-validated**: All 9,050 labels in `eval/data/labels_extended.jsonl` were generated by `gemini-3.1-flash-lite` without human expert annotation. A 300-pair cross-model audit against `gemini-3.5-flash-lite` measured **72.00% exact agreement** and quadratic weighted **$\kappa = 0.6815$** (below the 0.70 threshold; linear weighted $\kappa = 0.6029$, unweighted $\kappa = 0.5424$).
2. **Synthetic CV Benchmark Scope**: The 25-CV Phase 2 evaluation (`eval/data/synthetic_cvs.jsonl`) is a regression benchmark validating role routing, seniority alignment, canonical taxonomy extraction, zero-skill gating, and bias guards rather than a real-world candidate generalization study. `Seniority Mismatch@5` uses the same rule-based seniority classifier as the ranking penalty (so 0.0% is by construction rather than an independent ground-truth audit) and is measured across 5 entry-level synthetic CVs.
3. **Single Zero-Skill Synthetic CV**: The zero-skill leak check is based on a single zero-skill synthetic CV (`cv_20`), so its 0.0% rate is not statistically meaningful.
4. **Zero-Strict Query Exclusion**: 4 queries (`q23`, `q36`, `q57`, `h23`) have zero score-2 ground-truth items and are excluded from all strict metrics ($N=86$ Combined, $N=57$ Easy, $N=29$ Hard).
5. **Pooling Cutoff & Pooling Bias**: Candidate pooling was performed up to depth 50 (plus depth 20 for first-stage ablations and depth 10 for live job-dedup runs); unretrieved items in the 35,963-chunk corpus remain unjudged, and labels for newly retrieved candidates were added after initial retrieval runs.
6. **Historical Dataset Scope**: Postings come from a US-heavy 2023–2024 LinkedIn snapshot.
7. **Latency Scope**: Reported retrieval latency covers embedding, Qdrant search, and reranking only; it excludes the Gemini synthesis call.
8. **Docker CPU Execution**: Docker stack verified (build, `/health`, queries, upload limit) on CPU-only; the reranker is slower in the container than the GPU benchmark, and eval numbers are from local GPU runs.

---

## Setup & Usage

### Prerequisites

- Python `>= 3.10` and Node.js `>= 20`
- Qdrant binary (`bin/qdrant.exe`) or Docker Compose
- On a **clean clone**: `knowledge-base/data/jobs_clean.jsonl` and `job_chunks.jsonl` are present or generated via `knowledge-base/prepare_jobs.py` + `knowledge-base/chunk_jobs.py` (from Kaggle `postings.csv`); `qdrant_storage/` is gitignored and populated via `knowledge-base/ingest.py`; set `HF_HUB_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` on first run so `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` download into `~/.cache/huggingface`.

### 1. Local Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

> **PyTorch CUDA vs. CPU**: `pip install -r requirements.txt` installs the default CPU build of PyTorch from PyPI; CPU works out of the box, though cross-encoder reranking is slower. For NVIDIA GPU acceleration (used in the benchmark timings above), install the CUDA build of PyTorch before or after installing `requirements.txt`, for example:
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cu124
> ```

### 2. Start Full Qdrant Server & Verify Index

```powershell
$env:QDRANT__STORAGE__STORAGE_PATH = ".\qdrant_storage"
.\bin\qdrant.exe --disable-telemetry
```

If `qdrant_storage/` is empty, ingest the corpus first:

```powershell
python knowledge-base/ingest.py
```

Verify all 35,963 chunks / 6,804 jobs:

```powershell
python knowledge-base/verify_indexing.py
```

### 3. Run Backend & Frontend

```powershell
uvicorn careerpilot.api:app --reload --port 8000
```

```powershell
cd frontend
npm install
npm run dev
```

### 4. Docker Compose

```bash
cp .env.example .env
# 1. Start Qdrant
docker compose up -d qdrant
# 2. Ingest corpus into ./qdrant_storage (first time only)
docker compose run --rm backend python knowledge-base/ingest.py
docker compose run --rm backend python knowledge-base/verify_indexing.py
# 3. Start full stack (Frontend :3000, Backend :8000, Qdrant :6333)
docker compose up -d
```

> **Windows HuggingFace Cache Symlinks**: `docker-compose.yml` mounts `${USERPROFILE}/.cache/huggingface` (or `${HOME}/.cache/huggingface`) read-only into `/root/.cache/huggingface`. On Windows, if `~/.cache/huggingface/hub` is a symlink or junction to another drive, Docker cannot follow host symlinks outside the mounted directory—set `HF_CACHE_DIR` in `.env` to the real target folder (e.g. `HF_CACHE_DIR=D:/path/to/HuggingFace`).

### 5. Verification Commands

- **Backend lint**: `ruff check careerpilot eval tests knowledge-base`
- **Fast CI tests (mocked, no model downloads)**: `pytest -m "not slow" -v`
- **Full local test suite (includes real HuggingFace weight tests)**: `pytest tests/ -v`
- **Evaluation suite**: `python eval/run.py --stages all --check-determinism` (or `--stages from-cache --check-determinism`)
- **Frontend checks**: `cd frontend && npx tsc -b --noEmit && npm run lint && npm run build`

---

## License

MIT License.
