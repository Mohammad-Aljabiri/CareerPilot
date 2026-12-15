# CareerPilot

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
 [TriModalRouter]
   ├── Counting / Comparison / Top-Tools ──▶ PandasAnalyticsEngine (6,804 jobs, zero-hallucination)
   ├── Qualitative Job Search            ──▶ CareerPilotRetriever (BGE-M3 Dense+Sparse RRF + BGE-Reranker-v2-m3) + GeminiSynthesizer
   └── CV Text / PDF / TXT / MD Upload   ──▶ CVParser + CVMatcher (64-skill taxonomy + gap analysis)
```

### Core Components

- **Query Router (`careerpilot/router.py`)**: Deterministic regex router separating statistical/comparison/top-tools queries, CV submissions, and semantic job questions.
- **Deterministic Analytics (`careerpilot/pandas_engine.py`)**: Computes single-skill counts, multi-skill/comparison counts (e.g., `Docker, Kubernetes, or AWS`, `Python vs TypeScript`), role-filtered top tools (e.g., `Most requested tools in data roles`), remote ratios, and annualized salary stats over `jobs_clean.jsonl`.
- **Hybrid RAG & Reranker (`careerpilot/retriever.py`, `careerpilot/reranker.py`, `careerpilot/vector_store.py`)**: `BAAI/bge-m3` 1024-d dense + sparse lexical retrieval with Qdrant RRF fusion, followed by `BAAI/bge-reranker-v2-m3` (`FP32`, `max_length=192`, `prefetch_limit=15`, `max_chunks_per_job=1`, `top_k=5`) and Gemini synthesis (`careerpilot/gemini_synthesizer.py`) with offline extractive fallback.
- **CV Parser & Matcher (`careerpilot/cv_parser.py`, `careerpilot/cv_matcher.py`)**: Supports `.pdf` (`pypdf` + optional Gemini vision OCR fallback), `.txt`, `.md`, and pasted CV text in both the Resume tab and Chat tab, with a configurable upload size cap (`MAX_CV_UPLOAD_MB=10`). `.docx` is not supported.
- **Frontend (`frontend/`)**: React 19 + TypeScript + Vite + Tailwind CSS v4 with interactive citation chips, skills-gap visualizer, analytics presets, and evaluation modal.

---

## Retrieval Benchmark (Full 35,963-Chunk Index)

Evaluated via `eval/run.py --stages all --check-determinism` against the full Qdrant server (`35,963` chunks, `6,804` jobs) on **90 queries** (60 Easy, 30 Hard), reusing **7,449** existing ratings in `eval/data/labels_extended.jsonl`.

### 1. Live Production Pipeline (Job-Level Primary, `top_k=10`, `prefetch=15`, `max_chunks_per_job=1`)

| Split | Pipeline | Job nDCG@10 (95% CI) | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Combined (`90`, $N_{\text{strict}}=85$) | Hybrid RRF | 0.4949 [0.4407, 0.5494] | 34.8% [0.2847, 0.4118] | 67.8% [0.5978, 0.7534] | 33.9% |
| Combined (`90`, $N_{\text{strict}}=85$) | **Hybrid + Reranker** | **0.5115** [0.4561, 0.5670] | **42.8%** [0.3600, 0.4988] ($p=0.0001$) | **70.4%** [0.6267, 0.7800] | 32.7% |
| Easy (`60`, $N_{\text{strict}}=57$) | Hybrid RRF | 0.6547 [0.6196, 0.6903] | 47.7% [0.4035, 0.5509] | 91.0% [0.8600, 0.9533] | 10.8% |
| Easy (`60`, $N_{\text{strict}}=57$) | **Hybrid + Reranker** | **0.6708** [0.6346, 0.7068] | **57.5%** [0.5052, 0.6456] ($p=0.0002$) | **94.3%** [0.9067, 0.9733] | 9.1% |
| Hard (`30`, $N_{\text{strict}}=28$) | Hybrid RRF | 0.1754 [0.1243, 0.2287] | 8.6% [0.0357, 0.1429] | 21.3% [0.1400, 0.2933] | 80.0% |
| Hard (`30`, $N_{\text{strict}}=28$) | **Hybrid + Reranker** | **0.1930** [0.1380, 0.2496] | **12.9%** [0.0714, 0.1857] | **22.7%** [0.1467, 0.3133] | 78.6% |

### 2. Chunk-Level Architecture Ablation (Combined, `N=90`, $N_{\text{strict}}=85$)

| System | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI) | Strict MRR | Strict Recall@20 | Unjudged@10 | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense-only (`BGE-M3`) | 58.2% / 20.7% | 0.3584 | 0.3593 [0.312, 0.409] | 0.4698 | 24.1% | 21.8% | 113.8 / 124.6 |
| Sparse-only (`BGE-M3`) | 66.7% / 33.7% | 0.4557 | 0.4343 [0.380, 0.488] | 0.4907 | 38.5% | 23.3% | 106.6 / 123.0 |
| Hybrid RRF | 64.2% / 29.6% | 0.4343 | 0.4302 [0.380, 0.482] | 0.5573 | 37.4% | 22.3% | 110.5 / 122.7 |
| **Hybrid + Reranker (Depth 15, FP32, len=192)** | **70.4% / 38.6%** | **0.5177** | **0.4892** [0.433, 0.544] | **0.5904** | 27.2% | 22.3% | **755.7 / 820.8** |

- **Measured End-to-End Latency** (`cuda`, `torch.float32`, `max_length=192`, GTX 1660 SUPER, 3 warmups, 90 queries): mean **760.34 ms** (encoding **86.50 ms**, Qdrant search **20.57 ms**, GPU rerank **653.13 ms**).
- **Determinism**: `1727 / 1727` metrics identical across two runs (`eval/run.py --stages all --check-determinism`).
- **CV Evaluation**: **Not evaluated** (`cv_benchmark.status = "not_evaluated"`).

### Known Limitations

1. **Relevance labels are LLM-judged, not human-validated**: All 7,449 labels in `eval/data/labels_extended.jsonl` were generated by `gemini-3.1-flash-lite` without human expert annotation. A 300-pair inter-judge audit against `gemini-3.5-flash-lite` measured 72.00% exact agreement and quadratic weighted $\kappa = 0.6815$.
2. **Unjudged Hard-Split Coverage on Full Index**: Because existing labels were reused without re-judging, Hard queries (`queries_hard.jsonl`, previously pooled against the 12,000-point SQLite snapshot) have 67.0%–78.6% unjudged top-10 results on the full 35,963-chunk index (scored as 0), whereas Easy queries have 0.0% chunk unjudged@10 at depth 15.
3. **Zero-Strict Query Exclusion**: 5 queries (`q23`, `q36`, `q57`, `h23`, `h26`) have zero score-2 ground-truth items and are excluded from all strict metrics ($N=85$ Combined, $N=57$ Easy, $N=28$ Hard).
4. **Historical Snapshot**: Postings are from a US-heavy 2023–2024 LinkedIn snapshot.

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

### 5. Verification Commands

- **Backend tests**: `pytest tests/ -v` (**64 passed**)
- **Evaluation suite**: `python eval/run.py --stages all --check-determinism` (or `--stages from-cache --check-determinism`)
- **Frontend checks**: `cd frontend && npx tsc -b --noEmit && npm run lint && npm run build`

---

## License

MIT License.
