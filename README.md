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

Evaluated via `eval/run.py` against the full Qdrant server (`35,963` chunks, `6,804` jobs) on **90 queries** (60 Easy, 30 Hard), with **9,050** total `gemini-3.1-flash-lite` ratings in `eval/data/labels_extended.jsonl` (`0.0%` unjudged@10 across all systems and splits).

### 1. Live Production Pipeline (Job-Level Primary, `top_k=10`, `prefetch=15`, `max_chunks_per_job=1`)

| Split | Pipeline | Job nDCG@10 (95% CI) | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Combined (`90`, $N_{\text{strict}}=86$) | Hybrid RRF | 0.5739 [0.5336, 0.6136] | 38.8% [0.3256, 0.4512] | 81.3% [0.7578, 0.8667] | 0.0% |
| Combined (`90`, $N_{\text{strict}}=86$) | **Hybrid + Reranker** | **0.5986** [0.5605, 0.6371] ($p=0.0323$) | **47.2%** [0.4070, 0.5372] ($p=0.0002$) | **86.9%** [0.8267, 0.9089] ($p=0.0041$) | **0.0%** |
| Easy (`60`, $N_{\text{strict}}=57$) | Hybrid RRF | 0.6556 [0.6195, 0.6922] | 49.1% [0.4175, 0.5649] | 91.0% [0.8600, 0.9533] | 0.0% |
| Easy (`60`, $N_{\text{strict}}=57$) | **Hybrid + Reranker** | **0.6683** [0.6306, 0.7060] | **57.5%** [0.5052, 0.6456] ($p=0.0038$) | **94.3%** [0.9067, 0.9733] ($p=0.0490$) | **0.0%** |
| Hard (`30`, $N_{\text{strict}}=29$) | Hybrid RRF | 0.4105 [0.3471, 0.4786] | 18.6% [0.1103, 0.2690] | 62.0% [0.5200, 0.7200] | 0.0% |
| Hard (`30`, $N_{\text{strict}}=29$) | **Hybrid + Reranker** | **0.4594** [0.3995, 0.5225] ($p=0.0284$) | **26.9%** [0.1793, 0.3655] ($p=0.0124$) | **72.0%** [0.6400, 0.8000] ($p=0.0236$) | **0.0%** |

### 2. Chunk-Level Architecture Ablation (Combined, `N=90`, $N_{\text{strict}}=86$)

| System | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI) | Strict MRR | Strict Recall@20 | Unjudged@10 | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense-only (`BGE-M3`) | 70.7% / 22.8% | 0.4185 | 0.4122 [0.371, 0.455] | 0.4927 | 23.8% | 0.0% | 113.8 / 124.6 |
| Sparse-only (`BGE-M3`) | 78.0% / 35.8% | 0.5172 | 0.4940 [0.450, 0.539] | 0.5409 | 39.7% | 0.0% | 106.6 / 123.0 |
| Hybrid RRF | 77.3% / 31.9% | 0.5010 | 0.4940 [0.453, 0.535] | 0.5991 | 35.8% | 0.0% | 110.5 / 122.7 |
| **Hybrid + Reranker (Depth 15, FP32, len=192)** | **86.2% / 41.6%** | **0.6049** | **0.5653** [0.528, 0.606] | **0.6587** | 27.3% | **0.0%** | **755.7 / 820.8** |

- **Measured End-to-End Latency** (`cuda`, `torch.float32`, `max_length=192`, GTX 1660 SUPER, 3 warmups, 90 queries): mean **760.34 ms** (encoding **86.50 ms**, Qdrant search **20.57 ms**, GPU rerank **653.13 ms**).
- **Determinism**: `1727 / 1727` metrics identical across two runs (`eval/run.py --stages from-cache --check-determinism`).
- **CV Evaluation**: **Not evaluated** (`cv_benchmark.status = "not_evaluated"`).

### Known Limitations

1. **Relevance labels are LLM-judged, not human-validated**: All 9,050 labels in `eval/data/labels_extended.jsonl` were generated by `gemini-3.1-flash-lite` without human expert annotation. A 300-pair inter-judge audit against `gemini-3.5-flash-lite` measured 72.00% exact agreement and quadratic weighted $\kappa = 0.6815$.
2. **Zero-Strict Query Exclusion**: 4 queries (`q23`, `q36`, `q57`, `h23`) have zero score-2 ground-truth items and are excluded from all strict metrics ($N=86$ Combined, $N=57$ Easy, $N=29$ Hard).
3. **Pooling Cutoff**: Candidate pooling was performed up to depth 50 (plus depth 20 for first-stage ablations and depth 10 for live job-dedup runs); unretrieved items in the 35,963-chunk corpus remain unjudged.
4. **Historical Snapshot**: Postings are from a US-heavy 2023–2024 LinkedIn snapshot.
5. **Latency Scope**: Reported latency covers retrieval and reranking only; it excludes the Gemini synthesis call.
6. **Hybrid RRF vs. Sparse Baseline**: At chunk level, hybrid RRF does not significantly outperform sparse-only (`nDCG@10` `0.4940` for both); the reranker provides the measurable gain.
7. **Docker Verification**: Docker setup is documented but was not run or verified.
8. **CV Evaluation**: CV skill-gap evaluation was not performed.
9. **Pooling Bias**: Labels for newly retrieved candidates were added after the first retrieval run, so labeling was influenced by retrieved results (pooling bias).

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

### 5. Verification Commands

- **Backend tests**: `pytest tests/ -v` (**64 passed**)
- **Evaluation suite**: `python eval/run.py --stages all --check-determinism` (or `--stages from-cache --check-determinism`)
- **Frontend checks**: `cd frontend && npx tsc -b --noEmit && npm run lint && npm run build`

---

## License

MIT License.
