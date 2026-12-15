# CareerPilot — Comprehensive Technical Architecture & Project Review Report
**Date**: November 2026 | **Author**: CareerPilot Core Team  
**Repository**: `D:\M7md\My_Projects\CareerPilot`  
**Current Milestone**: Steps 1–9 Complete ✅ | 35,963 Chunks / 6,804 Jobs Indexed (Qdrant Server) | 53/53 Tests Passing 🚀

---

## 1. Executive Summary & Problem Formulation

**CareerPilot** is an end-to-end intelligent career assistant and job posting intelligence platform designed to help candidates navigate tech and AI job markets. Traditional RAG systems suffer from two major flaws in career applications:
1. **Counting & Aggregation Hallucinations**: Standard vector search cannot answer statistical questions (e.g., *"How many postings require Docker?", "What is the average salary for backend roles in Austin?"*), frequently hallucinating numbers based on retrieved chunk counts.
2. **Ungrounded / Superficial Matching**: Generic LLM resume evaluations provide hand-wavy feedback without citing real job market requirements or quantifying candidate-job skill gaps.

CareerPilot solves these problems through a **Tri-Modal Architecture**:
* **Quantitative / Statistical Inquiries** $\to$ Routed deterministically to a **Pandas Analytics Engine** over structured data (zero hallucination).
* **Qualitative Domain & Role Queries** $\to$ Routed to a **Hybrid Vector RAG Pipeline** (BGE-M3 Dense + Sparse RRF + Cross-Encoder Reranker) with grounded LinkedIn citations.
* **Resume Submissions** $\to$ Routed to an **Automated CV Parser & Skills Gap Analysis Engine** evaluating candidate fit against real postings and identifying missing technical requirements.

```
                              ┌──────────────────────────────────────────────┐
                              │     User Query / Document Upload             │
                              └──────────────────────┬───────────────────────┘
                                                     │
                                                     ▼
                                          [Tri-Modal Intent Router]
                                                     │
                   ┌─────────────────────────────────┼─────────────────────────────────┐
                   ▼                                 ▼                                 ▼
      [1. Statistical / Counting]          [2. Qualitative Job Q&A]         [3. Resume / CV Upload]
                   │                                 │                                 │
                   ▼                                 ▼                                 ▼
         [Pandas Engine]                 [BGE-M3 Hybrid Retrieval]              [CV Document Parser]
     (Zero-Hallucination Stats)         (Dense 1024d + Sparse Lexical)         (Local Text + Vision Fallback)
                   │                                 │                                 │
                   ▼                                 ▼                                 ▼
        Direct Analytical Answer           [BGE-Reranker-v2-m3]              [Technical Skill Taxonomy]
                                           (Cross-Encoder Reranking)          (Candidate vs Job Set Math)
                                                     │                                 │
                                                     ▼                                 ▼
                                          [Gemini 3.8 Synthesizer]             [Market Gap Visualizer]
                                        (Grounded LinkedIn Citations)         (Fit % + Missing Skills Gap)
```

---

## 2. Dataset & Data Processing Pipeline

* **Raw Corpus**: Kaggle *"LinkedIn Job Postings (2023–2024)"* by `arshkon` (~516 MB, ~124k rows, 31 columns).
* **Step 1: Tech/AI Filtering**: Regex-filtered to 6,804 software engineering, ML, AI, data, cloud, and backend postings (`knowledge-base/prepare_jobs.py`).
* **Step 2: Cleaning & Deduplication**: Stripped HTML, unescaped HTML entities, removed short descriptions (< 300 chars), eliminated duplicates $\to$ `knowledge-base/data/jobs_clean.jsonl` (6,804 records, 26.7 MB).
* **Step 3: Section-Aware Chunking**: Built a domain-aware chunker (`careerpilot/chunker.py`) partitioning postings into **35,963 section chunks** with search-context headers (`Job Title | Company | Location | Section`):
  * Requirements: 12,209 chunks (33.9%)
  * About / Summary: 10,476 chunks (29.1%)
  * Benefits / Perks: 6,671 chunks (18.5%)
  * Responsibilities: 6,036 chunks (16.8%)
  * General: 571 chunks (1.6%)
* **Step 4: Vector Ingestion**: Embedded with **BAAI/bge-m3** (CUDA FP16, 1024-dim dense + sparse lexical weights) into **Qdrant**:
  * **Full Server Index (`qdrant_storage/`)**: **35,963 points (6,804 unique postings)** via `QDRANT_URL=http://localhost:6333`.
  * **Partial Embedded Snapshot (`knowledge-base/qdrant_db`)**: **12,000 points (2,350 unique postings)** used only when `QDRANT_URL` is unset.

---

## 3. Core Component Implementation

### A. Tri-Modal Query Intent Router (`careerpilot/router.py`)
* Deterministic rule-based and regex classifier detecting query intent:
  * `COUNTING_ANALYTICS`: Keyword heuristics (`"how many"`, `"count"`, `"average salary"`, `"percentage"`, `"most popular"`, `"distribution"`).
  * `CV_MATCHING`: Detects resume inputs, experience summaries, or document payloads.
  * `SEMANTIC_RETRIEVAL`: Natural language questions about role responsibilities, company cultures, and qualification patterns.

### B. Deterministic Pandas Analytics Engine (`careerpilot/pandas_engine.py`)
* Operates on the full 6,804-posting DataFrame.
* Executes zero-hallucination statistical queries: tool/skill frequencies, salary averages by location/seniority, and remote policy distributions.

### C. Dense + Sparse Hybrid Retrieval & Reranker (`careerpilot/retriever.py`)
* **Two-Stage Retrieval**:
  1. **Qdrant Hybrid Search**: Combines 1,024-dim dense cosine similarity with sparse BM25-like lexical token weights via Reciprocal Rank Fusion (RRF).
  2. **Cross-Encoder Scoring**: Top candidates are scored using `BAAI/bge-reranker-v2-m3` across full sequence representations.
* **Grounded Citations**: Formats exact company names, locations, pay periods, and verified direct LinkedIn job URLs.

### D. Automated CV Matching & Skill Gap Analysis (`careerpilot/cv_matcher.py`)
* **Document Extraction**: PDF/DOCX local text extraction with Multimodal Vision fallback for complex multi-column or scanned CVs (`careerpilot/cv_parser.py`).
* **Taxonomy Matching**: Maps text against a 40+ canonical technical skill taxonomy using regex aliases.
* **Set-Theoretic Gap Analysis**:
  $$\text{Matching Skills} = \text{Candidate Skills} \cap \text{Job Requirements}$$
  $$\text{Missing Skills} = \text{Job Requirements} \setminus \text{Candidate Skills}$$
  $$\text{Fit Percentage} = \frac{|\text{Matching Skills}|}{|\text{Job Requirements}|} \times 100$$
* Produces tailored recommendations based on missing technical skills and seniority gaps.

### E. LLM Synthesis (`careerpilot/gemini_synthesizer.py`)
* Grounded natural language synthesis using **Gemini 3.8 Flash** via the Gemini API, strictly constrained to retrieved context with inline citation chips `[1, 2]`.

---

## 4. Empirical Benchmark Results (Step 8 Verified)

The project includes an automated test harness (`careerpilot/evaluator.py`) executed against the live 12,000-chunk index:

### Phase 1: Information Retrieval (IR) Benchmark (20 Domain Queries)
| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated Queries** | 20 | 20+ | ✅ PASS |
| **Mean Precision@5** | **94.0%** | $\ge$ 60.0% | ✅ PASS |
| **Mean Recall@5** | **100.0%** | $\ge$ 75.0% | ✅ PASS |
| **Mean Reciprocal Rank (MRR)** | **0.975** | $\ge$ 0.750 | ✅ PASS |
| **Cross-Encoder Reranker Hit Uplift** | **95.0%** | $\ge$ 80.0% | ✅ PASS |

*Category MRR Breakdown*: AI/ML (1.000), Backend (1.000), Data Engineering (1.000), DevOps/Cloud (1.000), Frontend (0.833).

### Phase 2: Candidate CV Matching & Skills Gap Benchmark (200 Real Job Matches)
* Evaluated across 20 candidate profiles matched against 10 real job postings each (**200 real candidate-to-job evaluations**):

| Metric | Measured Value | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Total Evaluated Matches** | 200 (20 CVs × 10 Jobs) | 20+ | ✅ PASS |
| **Skill Extraction Precision** | **98.8%** | $\ge$ 85.0% | ✅ PASS |
| **Skill Extraction Recall** | **98.4%** | $\ge$ 80.0% | ✅ PASS |
| **Skill Extraction F1 Score** | **98.5%** | $\ge$ 85.0% | ✅ PASS |
| **Mean Fit Percentage** | **90.8%** | 50.0% – 95.0% | ✅ PASS |

*Seniority Calibration*: Entry Level: **87.0%** | Associate: **90.3%** | Mid-Senior: **93.3%**.  
*Top Market-Wide Skill Gaps Identified*: **Java** (53 jobs), **Azure** (50), **GCP** (42), **CI/CD** (37), **AWS** (33).

---

## 5. Frontend & Serving Architecture

* **Frontend**: React 19, TypeScript, Vite, Tailwind CSS (`frontend/`).
  * Editorial typography: Newsreader serif headings, Plus Jakarta Sans body, JetBrains Mono metadata.
  * Interactive citation chips: Clickable numeric tags `[1, 2]` scrolling smoothly to grounded job cards.
  * Historical market notice banner with persistence.
  * Evaluation benchmark modal visualizer.
* **Backend API**: FastAPI + Uvicorn exposing `/api/v1/query`, `/api/v1/search`, `/api/v1/cv/match`, `/api/v1/cv/upload`, `/api/v1/eval/summary`.
* **Automated Test Suite**: **53 passed in ~34s (100% pass rate)**.
* **Containerization**: Root `Dockerfile` (FastAPI), `frontend/Dockerfile` (Node multi-stage to NGINX), and `docker-compose.yml`.

---

## 6. Architecture Trade-Offs & Open Questions for Critique

*(These are specific areas where input and review would be valuable)*

1. **Embedded SQLite Qdrant vs. Client-Server Architecture**:
   * *Current State*: Qdrant runs in embedded local mode (`QdrantClient(path=...)`), using an exclusive `.lock` file.
   * *Limitation*: Prevents concurrent multi-process access (e.g., background ingestion workers cannot run while the FastAPI server is running).
   * *Critique Angle*: When and how should this transition to containerized Qdrant server mode (`docker-compose` service on port 6333) in production?

2. **Cross-Encoder Latency vs. Throughput**:
   * *Current State*: `BAAI/bge-reranker-v2-m3` achieves a 95% hit uplift, but scoring 15–20 full candidate sequences on desktop GPU adds ~300–800ms of latency per user search.
   * *Critique Angle*: Would two-stage pruning (scoring only top-5 with cross-encoder) or switching to ColBERT / late-interaction representation (BGE-M3 native ColBERT multi-vector) provide a better latency-quality Pareto frontier?

3. **Taxonomy-Based Regex Extraction vs. LLM / Zero-Shot NER**:
   * *Current State*: Skill extraction uses a curated 40+ skill regex taxonomy. Precision is 98.8%, but it cannot identify emerging or unlisted tools outside the dictionary.
   * *Critique Angle*: Should we introduce a hybrid approach—taxonomy for high-speed known skills + lightweight zero-shot NER / LLM extraction for long-tail skills?

4. **Streaming Token Generation**:
   * *Current State*: LLM responses from Gemini 3.8 Flash are generated as a complete block before returning to the frontend.
   * *Critique Angle*: Implementation of Server-Sent Events (SSE) or WebSocket streaming for the chat interface to improve perceived latency.

5. **Dataset Freshness Strategy**:
   * *Current State*: Grounded in Kaggle 2023–2024 LinkedIn historical data with explicit UI disclaimers.
   * *Critique Angle*: Best architectural pattern for continuous automated incremental scraping / indexing of live job feeds without re-indexing from scratch.
