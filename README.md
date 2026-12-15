# CareerPilot 🚀
### Intelligent Career Assistant & Job Market Intelligence Platform

**CareerPilot** is an end-to-end career intelligence engine designed to help candidates navigate tech and AI job markets. It features a tri-modal query router, deterministic pandas counting engine, dense + sparse hybrid RAG with cross-encoder reranking, and an automated CV parsing & missing skills gap analysis pipeline.

---

## 📌 Dataset & Caveats

* **Dataset**: Kaggle's *"LinkedIn Job Postings (2023–2024)"* by `arshkon` (6,804 cleaned tech/AI postings, 35,963 section-aware chunks).
* **Vector Index Modes**:
  * **Full Server Index (Default in `.env` / `.env.example`)**: `QDRANT_URL=http://localhost:6333` backed by `qdrant_storage/` (**35,963 chunks / 6,804 unique jobs**). Start locally with:
    ```powershell
    $env:QDRANT__STORAGE__STORAGE_PATH = ".\qdrant_storage"
    .\bin\qdrant.exe --disable-telemetry
    ```
  * **Partial Embedded Snapshot (`knowledge-base/qdrant_db`)**: Fallback when `QDRANT_URL` is unset (**12,000 chunks / 2,350 unique jobs**).
* **Mandatory Caveats**: The dataset is a **2023–2024 historical snapshot** and is **US-heavy**. Retrieval citations reflect postings active during this snapshot window.

---

## 🏛️ System Architecture

```
User Query / Document Upload
            │
            ▼
    [Tri-Modal Router]
            ├── (1) Quantitative / Counting ──▶ [Pandas Analytics Engine] (Zero Hallucination)
            ├── (2) Qualitative / Job Q&A   ──▶ [Hybrid Vector RAG + BGE Cross-Encoder Reranker]
            └── (3) Resume / CV Upload      ──▶ [CV Parser + Taxonomy Matcher + Gap Analysis]
```

### Core Components
1. **Tri-Modal Router (`careerpilot/router.py`)**: Directs queries deterministically based on intent:
   * **Counting & Aggregations**: Routed to [pandas_engine.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/pandas_engine.py) (e.g., *"How many postings mention Docker?", "Average salary for AI roles in SF?"*). Eliminates RAG counting hallucinations.
   * **Qualitative Inquiries**: Routed to [retriever.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/retriever.py) for grounded hybrid retrieval.
   * **Candidate CV Submissions**: Routed to [cv_matcher.py](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_matcher.py) for skills gap analysis.
2. **Dense + Sparse Hybrid RAG (`careerpilot/retriever.py`)**:
   * **Embeddings**: `BAAI/bge-m3` (CUDA FP16, 1024-dim dense + sparse term weights).
   * **Vector Store**: Qdrant with Reciprocal Rank Fusion (RRF) and metadata payload indexes.
   * **Cross-Encoder Reranker**: `BAAI/bge-reranker-v2-m3` scoring candidate passages.
   * **Grounded Citations**: Formats exact company names, locations, salaries, and direct clickable LinkedIn posting URLs.
3. **CV Parsing & Skill Gap Engine (`careerpilot/cv_matcher.py`)**:
   * Ingests candidate CVs (PDF text extraction with Multimodal Vision fallback for complex layouts).
   * Extracts candidate profiles against a curated 40+ technical skill taxonomy.
   * Computes candidate-job fit score and generates actionable recommendations for missing requirements.
4. **Two-Phase Evaluation Suite (`careerpilot/evaluator.py`)**:
   * Automated benchmark evaluating IR metrics (Recall@5, Precision@5, MRR) and CV matching calibration across 20 synthetic candidate profiles.

---

## 📊 Benchmark Evaluation Results (Step 8)

CareerPilot underwent rigorous evaluation across two benchmark suites:

### Phase 1: Information Retrieval (IR) Benchmark (20 Queries, 12,000 Chunks)
Evaluated across diverse tech domains (AI/ML, Backend, Data Engineering, DevOps/Cloud, Frontend):

| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated Queries** | 20 | 20+ | ✅ PASS |
| **Mean Precision@5** | **94.0%** | $\ge$ 60.0% | ✅ PASS |
| **Mean Recall@5** | **100.0%** | $\ge$ 75.0% | ✅ PASS |
| **Mean Reciprocal Rank (MRR)** | **0.975** | $\ge$ 0.750 | ✅ PASS |
| **Cross-Encoder Hit Uplift** | **95.0%** | $\ge$ 80.0% | ✅ PASS |

### Phase 2: Candidate CV & Skill Gap Benchmark (20 Profiles, 200 Real Job Matches)
Evaluated across Entry Level, Associate, and Mid-Senior tiers against 10 real job postings each:

| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated Matches** | 200 (20 CVs × 10 Jobs) | 20+ | ✅ PASS |
| **Skill Extraction Precision** | **98.8%** | $\ge$ 85.0% | ✅ PASS |
| **Skill Extraction Recall** | **98.4%** | $\ge$ 80.0% | ✅ PASS |
| **Skill Extraction F1 Score** | **98.5%** | $\ge$ 85.0% | ✅ PASS |
| **Mean Fit Percentage** | **90.8%** | 50.0% – 95.0% | ✅ PASS |

---

## 🚀 Quick Start & Setup

### 1. Environment Setup
```bash
# Navigate to project root
cd CareerPilot

# Activate virtual environment
.\knowledge-base\.venv\Scripts\activate   # Windows
# source knowledge-base/.venv/bin/activate # Linux / macOS

# Install package in editable mode
pip install -e .
```

### 2. Run Test Suite
```bash
pytest -v
# Output: 53 passed in ~30s (100% pass rate)
```

### 3. Run Benchmark Suite
```bash
# Run CV matching benchmark
python knowledge-base/run_evaluation.py --phase cv

# Run retrieval benchmark
python knowledge-base/run_evaluation.py --phase retrieval

# Run full evaluation
python knowledge-base/run_evaluation.py --phase all
```

### 4. Start Backend API (Local Development)
```bash
uvicorn careerpilot.api:app --reload --port 8000
```
Interactive Swagger API documentation: `http://localhost:8000/docs`.

### 5. Start Frontend UI (Local Development)
```bash
cd frontend
npm install
npm run dev
```
Interactive UI will open at `http://localhost:5173`.

### 6. Multi-Container Production Deployment (Docker Compose)
To launch the full CareerPilot stack (FastAPI Backend + React Frontend + Qdrant Vector Store):
```bash
docker compose up --build
```
* **Frontend Application**: `http://localhost:3000`
* **FastAPI Backend & Swagger**: `http://localhost:8000/docs`
* **Qdrant REST API**: `http://localhost:6333/dashboard`

---

## 📂 Repository File Structure

```
CareerPilot/
├── careerpilot/                      # Core package
│   ├── api.py                        # FastAPI endpoints (/health, /search, /query, /cv/match, /cv/upload, /eval/summary)
│   ├── chunker.py                    # Section chunker & splitter
│   ├── config.py                     # Configuration & offline hub flags
│   ├── cv_matcher.py                 # Skills taxonomy, fit calculation & gap analysis
│   ├── cv_parser.py                  # PDF parser & vision fallback
│   ├── embeddings.py                 # BGE-M3 Dense + Sparse embedder
│   ├── evaluator.py                  # Two-Phase evaluation engine
│   ├── pandas_engine.py              # Zero-hallucination stats engine
│   ├── reranker.py                   # BGE-Reranker-v2-m3 cross-encoder
│   ├── retriever.py                  # Qdrant RRF hybrid retrieval & citations
│   ├── router.py                     # Tri-modal query intent classifier
│   └── vector_store.py               # Qdrant client & collection management
├── knowledge-base/
│   ├── data/                         # Cleaned postings, chunks & benchmark JSONs
│   ├── qdrant_db/                    # Local Qdrant vector database
│   ├── chunk_jobs.py                 # Section chunking CLI runner
│   ├── ingest.py                     # Ingestion & embedding CLI runner
│   ├── prepare_jobs.py               # Filtering and text cleaning runner
│   └── run_evaluation.py             # Two-Phase benchmark CLI runner
├── tests/                            # Pytest suite (53/53 tests passing)
│   ├── test_api.py                   # 12 tests (Search, Router, Upload, Eval Summary)
│   ├── test_chunker.py               # 6 tests
│   ├── test_cv_matcher.py            # 3 tests
│   ├── test_cv_parser.py             # 4 tests
│   ├── test_evaluator.py             # 5 tests
│   ├── test_retriever.py             # 7 tests
│   ├── test_router.py                # 4 tests
│   └── test_vector_store.py          # 4 tests
├── frontend/                         # React 19 + TypeScript + Vite + Tailwind CSS
│   ├── src/                          # Multi-mode UI (Job Q&A, CV Dropzone, Gap Analysis, Eval Modal)
│   ├── Dockerfile                    # Multi-stage frontend Docker build
│   └── nginx.conf                    # SPA NGINX reverse-proxy configuration
├── Dockerfile                        # Backend Docker container specification
├── docker-compose.yml                # Multi-container orchestration (FastAPI + React + Qdrant)
├── PROJECT_STATUS.md                 # Project handover & milestone tracker
└── pyproject.toml                    # Package build specification
```

---

## 📜 License
MIT License.
