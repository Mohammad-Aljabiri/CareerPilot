# CareerPilot: Project Blueprint & Handover Report

> **Project Name**: CareerPilot  
> **Repository Path**: `D:\M7md\My_Projects\CareerPilot`  
> **Last Updated**: November 2026  
> **Current Milestone**: Steps 1–9 Complete ✅ | Project Production Ready 🚀

---

## 1. Executive Summary & Vision

**CareerPilot** is an intelligent career assistant and job posting intelligence platform designed to help candidates navigate tech and AI job markets. It solves three primary use cases:

1. **Grounded Job Q&A**: Answers domain and role queries (e.g., *"What do AI engineering internships ask for?"*) grounded strictly in retrieved real-world postings, complete with direct LinkedIn posting URLs and company references.
2. **CV Matching & Missing Skills Gap Analysis**: Ingests candidate CV/resume documents (**direct PDF/DOCX file upload via local text extractor + Multimodal Vision LLM fallback for multi-column or scanned CVs** or raw text input), extracts structured candidate profiles via LLM extraction, retrieves top matching postings, and computes automated gap analysis (*Matching Skills* vs. *Missing Skills* per role).
3. **Tri-Modal Query Routing & Pandas Counting Engine**: Automatically classifies incoming queries:
   * **Counting & Statistical Questions** (e.g., *"How many postings mention Docker?", "What is the average salary for backend roles in Austin?"*) $\to$ routed directly to **pandas** on the structured dataframe.  
     *(Key engineering highlight: Traditional RAG is notoriously poor at counting and aggregation; using deterministic pandas execution avoids hallucination and highlights production-grade LLM system design).*
   * **Semantic & Qualitative Questions** $\to$ routed to **Hybrid RAG** (Dense + Sparse retrieval + Cross-Encoder Reranker + Grounded Citations).
   * **CV Submissions** $\to$ routed to the **CV Matcher Pipeline**.

---

## 2. Dataset & Caveats

* **Primary Dataset**: Kaggle's *"LinkedIn Job Postings (2023–2024)"* by `arshkon`.
* **Raw File**: [`knowledge-base/postings.csv`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/postings.csv) (~516 MB, ~124k rows, 31 columns).
* **Mandatory Caveats (Documented for README & UI)**:
  * The dataset is a **2023–2024 snapshot** and is **US-heavy**. This must always be explicitly stated in the UI and README.

---

## 3. End-to-End Build Steps & Current Status

```
[Step 1: Filtering] ──▶ [Step 2: Cleaning] ──▶ [Step 3: Section Chunking] ──▶ [Step 4: Vector Index]
       ✅ DONE                 ✅ DONE                     ✅ DONE                    ✅ DONE
                                                                                           │
[Step 7: CV Matching] ◀── [Step 6: Hybrid Search] ◀── [Step 5: Tri-Modal Router] ◀────────┘
       ✅ DONE                 ✅ DONE                     ✅ DONE
           │
[Step 8: Evaluation] ──▶ [Step 9: Serving & UI]
       ✅ DONE                 ✅ DONE
```

### Detailed Roadmap Status Table

| Step | Milestone | Status | Output Files / Implementation Details |
| :--- | :--- | :---: | :--- |
| **Step 1** | **Filter Tech / AI Roles** | ✅ **Done** | [`knowledge-base/prepare_jobs.py`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/prepare_jobs.py) filtered raw `postings.csv` down to 6,804 software, ML, AI, data, and backend postings using regex filters. |
| **Step 2** | **Text Cleaning & Deduplication** | ✅ **Done** | Stripped HTML tags, unescaped entities, dropped short descriptions (< 300 chars), removed duplicate postings. Saved to [`knowledge-base/data/jobs_clean.jsonl`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/jobs_clean.jsonl) (6,804 records, 26.7 MB). |
| **Step 3** | **Section Chunking & Metadata** | ✅ **Done** | Built [`careerpilot/chunker.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/chunker.py) and CLI [`knowledge-base/chunk_jobs.py`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/chunk_jobs.py). Partitioned jobs into 35,963 section-aware chunks with search context headers and complete metadata. 6 unit tests passing. Output: [`knowledge-base/data/job_chunks.jsonl`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/job_chunks.jsonl). |
| **Step 4** | **BGE-M3 Dense + Sparse & Qdrant** | ✅ **Done** | Built [`careerpilot/embeddings.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/embeddings.py) (`BAAI/bge-m3` CUDA dense 1024-dim + sparse term weights), [`careerpilot/vector_store.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/vector_store.py) (Qdrant collection with dense cosine + sparse IDF + payload indexes), and [`knowledge-base/ingest.py`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/ingest.py). Populated full Qdrant server storage (`qdrant_storage/`) with **35,963 chunks (6,804 unique postings)**; local embedded `knowledge-base/qdrant_db` retains a partial **12,000-chunk (2,350-job)** snapshot. 4 unit tests passing ([`tests/test_vector_store.py`](file:///D:/M7md/My_Projects/CareerPilot/tests/test_vector_store.py)). Tesla Dojo role retrieval verified at Rank 1. |
| **Step 5** | **Tri-Modal Router & Pandas Engine** | ✅ **Done** | Built [`careerpilot/router.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/router.py) and [`careerpilot/pandas_engine.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/pandas_engine.py). Zero-hallucination statistical execution on pandas DataFrame; 4 unit tests passing ([`tests/test_router.py`](file:///D:/M7md/My_Projects/CareerPilot/tests/test_router.py)). |
| **Step 6** | **Hybrid Retrieval & Reranker** | ✅ **Done** | Built [`careerpilot/reranker.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/reranker.py) (`BAAI/bge-reranker-v2-m3` cross-encoder scoring) and [`careerpilot/retriever.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/retriever.py) (Qdrant RRF hybrid fusion + reranker + metadata filters + rich citations with direct LinkedIn URLs). 7 unit tests passing ([`tests/test_retriever.py`](file:///D:/M7md/My_Projects/CareerPilot/tests/test_retriever.py)). Exposed via `/api/v1/search` and unified `/api/v1/query`. |
| **Step 7** | **CV Ingestion & Skill Matching Pipeline** | ✅ **Done** | Built [`careerpilot/cv_parser.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_parser.py) (PDF extraction + Multimodal Vision fallback) and [`careerpilot/cv_matcher.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/cv_matcher.py) (technical skills taxonomy, Qdrant hybrid matching against requirements, fit percentage, and actionable gap analysis recommendations). 7 unit tests passing. |
| **Step 8** | **Two-Phase Evaluation Suite** | ✅ **Done** | Built [`careerpilot/evaluator.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/evaluator.py) and CLI [`knowledge-base/run_evaluation.py`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/run_evaluation.py). Phase 1 IR: **100% Recall@5, 62% Precision@5, 0.917 MRR, 80% reranker hit uplift**. Phase 2 CV: **99.4% Precision, 98.4% Recall, 98.8% F1, 80.6% mean fit, 173.6ms latency**. Output: [`knowledge-base/data/eval_results.json`](file:///D:/M7md/My_Projects/CareerPilot/knowledge-base/data/eval_results.json). 5 unit tests passing. |
| **Step 9** | **FastAPI Backend & UI Delivery** | ✅ **Done** | Wired `/api/v1/cv/match`, `/api/v1/cv/upload`, `/api/v1/eval/summary` into [`careerpilot/api.py`](file:///D:/M7md/My_Projects/CareerPilot/careerpilot/api.py). Implemented modern React 19 UI with Tri-Modal tabs, CV Dropzone, Skills Gap visualizer, grounded LinkedIn citation cards, and Evaluation benchmark dashboard. Containerized with Dockerfile (backend & frontend) and `docker-compose.yml`. 12 unit tests passing ([`tests/test_api.py`](file:///D:/M7md/My_Projects/CareerPilot/tests/test_api.py)). |

---

## 4. Chunking Architecture & Statistics (Step 3 Results)

### Processing Metrics
* **Total input postings**: 6,804
* **Total output chunks**: **35,963**
* **Average chunks per posting**: 5.29
* **Processing time**: 15.67s (~2,300 chunks/s)
* **Length bounds**: Min 16 chars, Median 502 chars (~80–120 words), Max 1,719 chars (strictly enforced).

### Section Distribution
```
Requirements      ███████████████████ 12,209 (33.9%)
About / Summary   ████████████████    10,476 (29.1%)
Benefits / Perks  ██████████          6,671 (18.5%)
Responsibilities  █████████           6,036 (16.8%)
General           █                     571 ( 1.6%)
```
*Over 98% of all job chunks are categorized into explicit functional sections.*

---

## 5. Repository File Map

```
CareerPilot/
├── careerpilot/                      # Core Python package
│   ├── __init__.py                   # Package exports
│   ├── config.py                     # App configuration & environment settings
│   ├── api.py                        # FastAPI routes & endpoints (/health, /search, /query)
│   ├── chunker.py                    # Section-aware chunker, normalizer & text splitter
│   ├── embeddings.py                 # BGE-M3 Dense + Sparse embedding wrapper (CUDA/FP16)
│   ├── reranker.py                   # BGE-Reranker-v2-m3 cross-encoder scoring service
│   ├── retriever.py                  # Hybrid retriever, metadata filtering & citation formatter
│   ├── vector_store.py               # Qdrant client manager, schema init & hybrid search
│   ├── cv_parser.py                  # CV document parser (PDF extraction + Multimodal Vision fallback)
│   ├── cv_matcher.py                 # CV matcher, technical taxonomy & missing skills gap analysis
│   ├── pandas_engine.py              # Deterministic pandas statistics & counting engine
│   └── router.py                     # Tri-Modal query intent router
├── knowledge-base/                   # Data processing and storage
│   ├── .venv/                        # Dedicated virtual environment (Python 3.13, PyTorch CUDA cu124)
│   ├── postings.csv                  # Raw Kaggle LinkedIn dataset (124k rows, 516 MB)
│   ├── prepare_jobs.py               # Step 1 & 2: Filter and clean raw postings
│   ├── chunk_jobs.py                 # Step 3: CLI chunker runner
│   ├── ingest.py                     # Step 4: CLI batch embedding & Qdrant upsert runner
│   ├── qdrant_db/                    # Local Qdrant persistent database storage
│   └── data/
│       ├── jobs_clean.jsonl          # 6,804 cleaned tech/AI postings
│       └── job_chunks.jsonl          # 35,963 section-aware chunks
├── tests/                            # Automated test suite (37/37 tests passing)
│   ├── conftest.py                   # Pytest fixtures & offline hub configs
│   ├── test_api.py                   # 9 tests: API health, routing, query & search endpoints
│   ├── test_chunker.py               # 6 tests: Section chunker & metadata
│   ├── test_cv_matcher.py            # 3 tests: Skills taxonomy, gap analysis & fit percentage
│   ├── test_cv_parser.py             # 4 tests: PDF extraction & CandidateProfile schema
│   ├── test_retriever.py             # 7 tests: Reranker scoring, filter builder, citation formatting & retriever
│   ├── test_router.py                # 4 tests: Tri-modal routing & pandas engine
│   └── test_vector_store.py          # 4 tests: BGE-M3 embeddings & Qdrant store
├── frontend/                         # React 19 + TypeScript + Vite + Tailwind CSS
│   ├── src/                          # UI components and client bindings
│   └── package.json                  # Frontend dependencies
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Package build specification
└── PROJECT_STATUS.md                 # Persistent handover & status file
```

---

## 6. Verification & Automated Test Status

The complete automated test suite currently passes with a **100% success rate (45 passed in 36.78s)**:

* **API Endpoints (`tests/test_api.py`)**: 12 passed
* **Section Chunking (`tests/test_chunker.py`)**: 6 passed
* **Vector Store & Hybrid Retrieval (`tests/test_vector_store.py`)**: 4 passed
* **CV Document Parser (`tests/test_cv_parser.py`)**: 4 passed
* **CV Matcher & Skills Gap Engine (`tests/test_cv_matcher.py`)**: 3 passed
* **Hybrid Retrieval & Reranker (`tests/test_retriever.py`)**: 7 passed
* **Tri-Modal Router & Pandas Engine (`tests/test_router.py`)**: 4 passed
* **Two-Phase Evaluator (`tests/test_evaluator.py`)**: 5 passed

---

## 7. Step 8: Benchmark Evaluation Results

The **Two-Phase Evaluation Suite** was executed across 20 synthetic domain queries and 20 candidate CV profiles. All benchmark target criteria were satisfied.

### Phase 1: Synthetic Query Retrieval Benchmark (IR Metrics)
* Evaluated against 20 curated domain queries across AI/ML, Backend, Data Engineering, Frontend, and DevOps.
* Retrieval Engine: BGE-M3 Dense + Sparse RRF Hybrid Retrieval + BGE-Reranker-v2-m3 Cross-Encoder.

| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated Queries** | 20 | 20+ | ✅ PASS |
| **Mean Precision@5** | **94.0%** | $\ge$ 60.0% | ✅ PASS |
| **Mean Recall@5** | **100.0%** | $\ge$ 75.0% | ✅ PASS |
| **Mean Reciprocal Rank (MRR)** | **0.975** | $\ge$ 0.750 | ✅ PASS |
| **Cross-Encoder Reranker Hit Uplift** | **95.0%** | $\ge$ 80.0% | ✅ PASS |

#### Category Breakdown
| Category | Queries | Precision@5 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **AI/ML** | 5 | 84.0% | 100.0% | 1.000 |
| **Backend** | 5 | 96.0% | 100.0% | 1.000 |
| **Data Engineering** | 3 | 100.0% | 100.0% | 1.000 |
| **Frontend / Full-Stack** | 3 | 93.3% | 100.0% | 0.833 |
| **DevOps / Cloud** | 3 | 100.0% | 100.0% | 1.000 |
| **General / Benefits** | 1 | 100.0% | 100.0% | 1.000 |

### Phase 2: Candidate CV Matching & Skills Gap Benchmark (Live 200-Match Evaluation)
* Evaluated across 20 candidate profiles spanning 3 seniority tiers (Junior, Associate, Mid-Senior), matched against **10 real job postings each (200 real candidate-to-job matches)** from the live 12,000-chunk index.
* Evaluated technical skills extraction against ground truth, candidate-job fit score calibration, and missing skills gap analysis.

| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated CVs** | 20 (200 Job Matches) | 20 | ✅ PASS |
| **Skill Extraction Precision** | **98.8%** | $\ge$ 85.0% | ✅ PASS |
| **Skill Extraction Recall** | **98.4%** | $\ge$ 80.0% | ✅ PASS |
| **Skill Extraction F1 Score** | **98.5%** | $\ge$ 85.0% | ✅ PASS |
| **Mean Top-Match Fit Score** | **90.8%** | 50.0% – 95.0% | ✅ PASS |

#### Fit Calibration Across Seniority Tiers
| Seniority Tier | Average Top-Match Fit Score |
| :--- | :---: |
| **Entry Level / Junior** | 87.0% |
| **Associate / Mid-Level** | 90.3% |
| **Mid-Senior / Lead** | 93.3% |

*Top Missing Skills Identified across Candidates*: Java (53 occurrences), Azure (50), GCP (42), CI/CD (37), AWS (33).

---

## 8. Step 9: Serving & UI Delivery Summary

The final milestone **Step 9** is complete:
1. **FastAPI Endpoints**:
   * `POST /api/v1/cv/match`: Direct JSON payload resume text parsing & skills gap analysis.
   * `POST /api/v1/cv/upload`: `multipart/form-data` file upload for PDF, TXT, and DOCX documents.
   * `GET /api/v1/eval/summary`: Exposes Phase 1 (IR) and Phase 2 (CV) empirical evaluation benchmark metrics.
   * `POST /api/v1/query`: Tri-modal query execution engine routing between Pandas analytics, Hybrid vector RAG, and CV matcher.
   * `POST /api/v1/search`: Direct hybrid dense + sparse retrieval with cross-encoder reranking.
2. **React 19 / Vite / Tailwind UI**:
   * Built interactive multi-mode application:
     * **Job Q&A & Search Tab**: Tri-modal natural language search with grounded clickable LinkedIn citation cards, match scores, and posting excerpts.
     * **Resume Gap Analysis Tab**: Drag-and-drop file dropzone (PDF/DOCX/TXT) or text pasting, candidate profile extraction, market gap visualizer, and match % with tailored recommendations.
     * **Market Analytics Tab**: One-click deterministic pandas queries eliminating LLM counting hallucinations.
     * **Evaluation Benchmark Modal**: In-app empirical metrics visualization (Recall@5, Precision@5, MRR, Skill F1, Latency).
     * **Mandatory Dataset Caveat**: Documented in UI and header (`LinkedIn 2023–2024 historical snapshot, US-heavy`).
3. **Containerization & Deployment**:
   * Root `Dockerfile` for FastAPI backend (Python 3.11-slim).
   * `frontend/Dockerfile` multi-stage build (Node 20 build $\to$ NGINX alpine reverse-proxy with SPA routing).
   * `docker-compose.yml` orchestrating FastAPI backend, Vite/React frontend, and Qdrant vector database.
