# CareerPilot: Retrieval Architecture Evaluation Report

- **Run Timestamp**: 2026-12-15 19:09:14 UTC
- **Git Commit**: `eecfea7`
- **Vector Index**: `career_pilot_jobs` (server mode, 35,963 indexed chunks)
- **Queries**: 90 total (60 Easy, 30 Hard)
- **Strict Query Rule**: 86 queries with >=1 score-2 target; 4 zero-strict queries excluded from strict metrics (`q23`, `q36`, `q57`, `h23`)
- **Label Provenance**: Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.
- **Automated-Judge Limitation (Cross-Model Agreement)**: 300 sampled pairs (seed 42), `gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite` -> 72.00% exact agreement, quadratic weighted kappa = 0.6815 (below 0.70 threshold; linear weighted kappa = 0.6029, unweighted kappa = 0.5424). Reported retrieval metrics reflect automated LLM judgments rather than human-audited ground truth.
- **Ratings Reused**: 9,050 labels across 90 queries (gemini-3.1-flash-lite)
- **Runtime Config**: `rrf_sparse_weight=3.0`, `rrf_dense_weight=1.0`, `rerank_max_length=384`, `rerank_dtype=torch.float32`, `device=cuda`
- **Default Retrieval Config**: `hybrid_reranker (rrf=3:1, prefetch=15, max_chunks_per_job=1, dtype=torch.float32, max_length=384, device=cuda)`

## 1. Live Production Pipeline Evaluation (Job-Level Primary)

Evaluated end-to-end comparing the updated production pipeline (`3:1` Sparse:Dense RRF + BGEReranker at `max_length=384`, `torch.float32`, `top_k=10`, `prefetch_limit=15`, `max_chunks_per_job=1`) against the prior `1:1 Hybrid RRF` baseline.

| Split                    | Pipeline                             | Job nDCG@10 (95% CI)    | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 | Chunk nDCG@10 | Chunk Strict P@5 | Chunk Unjudged@10 |
| :----------------------- | :----------------------------------- | ----------------------: | ----------------------: | -----------------------: | --------------: | ------------: | ---------------: | ----------------: |
| Combined (90 / N_str=86) | Hybrid RRF (1:1 Baseline)            | 0.5754 [0.5348, 0.6154] |  39.5% [0.3349, 0.4581] |   81.8% [0.7622, 0.8689] |            0.0% |        0.4955 |            32.6% |              0.0% |
| Combined (90 / N_str=86) | **Hybrid + Reranker (3:1, len=384)** | 0.5919 [0.5503, 0.6335] |  46.7% [0.4023, 0.5326] |   85.8% [0.8133, 0.9000] |            0.0% |        0.5400 |            40.0% |              0.0% |
| Easy (60 / N_str=57)     | Hybrid RRF (1:1 Baseline)            | 0.6566 [0.6210, 0.6926] |  48.8% [0.4175, 0.5614] |   91.0% [0.8600, 0.9533] |            0.0% |        0.5797 |            41.8% |              0.0% |
| Easy (60 / N_str=57)     | **Hybrid + Reranker (3:1, len=384)** | 0.6669 [0.6251, 0.7091] |  57.5% [0.5018, 0.6491] |   93.0% [0.8900, 0.9633] |            0.0% |        0.6245 |            49.8% |              0.0% |
| Hard (30 / N_str=29)     | Hybrid RRF (1:1 Baseline)            | 0.4129 [0.3481, 0.4831] |  21.4% [0.1379, 0.2966] |   63.3% [0.5333, 0.7267] |            0.0% |        0.3272 |            14.5% |              0.0% |
| Hard (30 / N_str=29)     | **Hybrid + Reranker (3:1, len=384)** | 0.4420 [0.3794, 0.5052] |  25.5% [0.1793, 0.3310] |   71.3% [0.6200, 0.7933] |            0.0% |        0.3710 |            20.7% |              0.0% |

- **Live Pipeline Latency Delta (Production vs 1:1 Hybrid RRF Baseline)**: p50 `1610.76 ms` vs `111.17 ms` (`+1499.59 ms`), p95 `1627.75 ms` vs `126.26 ms` (`+1501.49 ms`).

### Live Pipeline Paired Bootstrap Tests (10,000 resamples, seed 42)

- **Combined**: Job nDCG@10: +0.0165 [-0.0088, 0.0417] (p=0.2032, ns, N=90); Job Strict P@5: +0.0721 [0.0279, 0.1163] (p=0.0013, sig, N=86); Job Lenient P@5: +0.0400 [0.0000, 0.0822] (p=0.0490, sig, N=90)
- **Easy**: Job nDCG@10: +0.0103 [-0.0179, 0.0377] (p=0.4703, ns, N=60); Job Strict P@5: +0.0877 [0.0351, 0.1404] (p=0.0007, sig, N=57); Job Lenient P@5: +0.0200 [-0.0167, 0.0600] (p=0.3095, ns, N=60)
- **Hard**: Job nDCG@10: +0.0291 [-0.0208, 0.0814] (p=0.2695, ns, N=30); Job Strict P@5: +0.0414 [-0.0345, 0.1241] (p=0.3512, ns, N=29); Job Lenient P@5: +0.0800 [-0.0133, 0.1733] (p=0.0966, ns, N=30)

## 2. Chunk-Level Architecture Ablation

### Combined Split (N=90, N_strict=86)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   70.7% / 22.8% | 0.4185 | 0.4122 [0.371, 0.455] |     0.4927 |           23.8% |        0.0% |    111.3 |    124.1 |
| Sparse-only (BGE-M3 Lexical)       |   78.0% / 35.8% | 0.5172 | 0.4940 [0.450, 0.539] |     0.5409 |           39.7% |        0.0% |    107.1 |    122.2 |
| Hybrid RRF (Dense + Sparse Fusion) |   78.0% / 31.6% | 0.4965 | 0.4892 [0.449, 0.530] |     0.5706 |           35.9% |        0.0% |    109.9 |    116.7 |
| Hybrid + Reranker (Cross-Encoder)  |   85.6% / 41.2% | 0.5869 | 0.5600 [0.520, 0.604] |     0.6186 |           30.8% |        0.0% |   1610.8 |   1627.8 |

### Easy Split (N=60, N_strict=57)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   77.3% / 28.1% | 0.4729 | 0.4658 [0.414, 0.512] |     0.6142 |           26.3% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   91.0% / 47.7% | 0.6294 | 0.5895 [0.549, 0.632] |     0.6575 |           41.6% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   87.3% / 41.0% | 0.5834 | 0.5669 [0.524, 0.607] |     0.7073 |           40.4% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   94.0% / 51.9% | 0.6773 | 0.6363 [0.594, 0.682] |     0.7328 |           33.8% |        0.0% |        — |        — |

### Hard Split (N=30, N_strict=29)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   57.3% / 12.4% | 0.3098 | 0.3050 [0.256, 0.354] |     0.2538 |           18.8% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   52.0% / 12.4% | 0.2929 | 0.3029 [0.244, 0.364] |     0.3116 |           35.8% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   59.3% / 13.1% | 0.3227 | 0.3340 [0.279, 0.395] |     0.3020 |           27.0% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   68.7% / 20.0% | 0.4061 | 0.4074 [0.351, 0.463] |     0.3941 |           25.0% |        0.0% |        — |        — |

### Paired Bootstrap Tests (Combined Split)

| Comparison                      | Metric     | Delta   | 95% CI             | p-value | Significant | N  |
| :------------------------------ | :--------- | ------: | -----------------: | ------: | ----------: | -: |
| Hybrid+Reranker vs. Hybrid RRF  | nDCG@10    | +0.0708 |   [0.0450, 0.0974] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict MRR | +0.0480 |  [-0.0286, 0.1273] |  0.2261 |          No | 86 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict P@5 | +0.0953 |   [0.0488, 0.1419] |  0.0000 |         Yes | 86 |
| Hybrid+Reranker vs. Sparse-only | nDCG@10    | +0.0660 |   [0.0449, 0.0878] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Sparse-only | Strict MRR | +0.0777 |  [-0.0049, 0.1597] |  0.0646 |          No | 86 |
| Hybrid+Reranker vs. Sparse-only | Strict P@5 | +0.0535 |   [0.0140, 0.0930] |  0.0080 |         Yes | 86 |
| Hybrid RRF vs. Sparse-only      | nDCG@10    | -0.0048 |  [-0.0278, 0.0177] |  0.6909 |          No | 90 |
| Hybrid RRF vs. Sparse-only      | Strict MRR | +0.0297 |  [-0.0328, 0.0945] |  0.3675 |          No | 86 |
| Hybrid RRF vs. Sparse-only      | Strict P@5 | -0.0419 | [-0.0791, -0.0023] |  0.0317 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | nDCG@10    | +0.0770 |   [0.0496, 0.1043] |  0.0000 |         Yes | 90 |
| Hybrid RRF vs. Dense-only       | Strict MRR | +0.0779 |   [0.0157, 0.1435] |  0.0154 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | Strict P@5 | +0.0884 |   [0.0535, 0.1233] |  0.0000 |         Yes | 86 |

## 3. Measured End-to-End Latency Breakdown

Measured on `cuda` (`torch.float32`, `max_length=384`, 3 warmup queries, 90 timed queries):

- **Encoding**: 85.27 ms
- **Qdrant Search**: 18.86 ms
- **Reranking**: 1461.41 ms
- **Total**: mean 1565.69 ms (p50 = 1610.76 ms, p95 = 1627.75 ms)

## 4. Extra Ablations

### 4.1 RRF Sparse:Dense Weighting

| Configuration                 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :---------------------------- | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Hybrid RRF (1:1 Sparse:Dense) |  0.4892 |     0.5706 |      31.6% |        0.0% |    109.9 |    116.7 |
| Hybrid RRF (2:1 Sparse:Dense) |  0.5063 |     0.5882 |      34.6% |        0.0% |    120.0 |    122.7 |
| Hybrid RRF (3:1 Sparse:Dense) |  0.5090 |     0.5847 |      36.0% |        0.0% |    108.5 |    122.9 |

### 4.2 Reranker Candidate Depth (10 / 15 / 20 / 50)

| Split    | Depth    | N / N_str | nDCG@5 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :------- | :------- | --------: | -----: | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Combined | Depth 10 |   90 / 86 | 0.5797 |  0.5302 |     0.6192 |      39.1% |        0.0% |   1003.2 |   1058.9 |
| Combined | Depth 15 |   90 / 86 | 0.5869 |  0.5600 |     0.6186 |      41.2% |        0.0% |   1611.6 |   1630.1 |
| Combined | Depth 20 |   90 / 86 | 0.5941 |  0.5728 |     0.6293 |      42.3% |        0.0% |   2113.3 |   2125.7 |
| Combined | Depth 50 |   90 / 86 | 0.5890 |  0.5718 |     0.6390 |      41.9% |        7.7% |   4568.3 |   4765.2 |
| Easy     | Depth 10 |   60 / 57 | 0.6755 |  0.6135 |     0.7482 |      49.8% |        0.0% |        — |        — |
| Easy     | Depth 15 |   60 / 57 | 0.6773 |  0.6363 |     0.7328 |      51.9% |        0.0% |        — |        — |
| Easy     | Depth 20 |   60 / 57 | 0.6825 |  0.6459 |     0.7481 |      53.3% |        0.0% |        — |        — |
| Easy     | Depth 50 |   60 / 57 | 0.6603 |  0.6386 |     0.7589 |      51.2% |        6.7% |        — |        — |
| Hard     | Depth 10 |   30 / 29 | 0.3881 |  0.3634 |     0.3656 |      17.9% |        0.0% |        — |        — |
| Hard     | Depth 15 |   30 / 29 | 0.4061 |  0.4074 |     0.3941 |      20.0% |        0.0% |        — |        — |
| Hard     | Depth 20 |   30 / 29 | 0.4173 |  0.4267 |     0.3957 |      20.7% |        0.0% |        — |        — |
| Hard     | Depth 50 |   30 / 29 | 0.4465 |  0.4381 |     0.4034 |      23.4% |        9.7% |        — |        — |

### 4.3 First-Stage Retriever Comparison (Rerank Depth 15)

| Pipeline                                             | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 |
| :--------------------------------------------------- | ------: | ---------: | ---------: | ----------: |
| Dense -> Rerank (Depth 15, FP32, len=384)            |  0.4908 |     0.5565 |      34.2% |        0.0% |
| Sparse -> Rerank (Depth 15, FP32, len=384)           |  0.5550 |     0.6362 |      41.6% |        0.0% |
| Hybrid RRF (1:1) -> Rerank (Depth 15, FP32, len=384) |  0.5542 |     0.6192 |      39.1% |        0.0% |
| Hybrid RRF (3:1) -> Rerank (Depth 15, FP32, len=384) |  0.5600 |     0.6186 |      41.2% |        0.0% |

## 5. CV Matching Benchmark (Phase 2)

- **Status**: `evaluated` (20 synthetic candidate profiles, With BGEReranker (Production Parity))
- **Runtime Config**: `device=cuda`, `reranker_dtype=torch.float32`, `reranker_max_length=384`

| Metric                        | Value     | Details                               |
| :---------------------------- | --------: | ------------------------------------: |
| Role Hit@5                    |     95.0% |                                20 CVs |
| Skill Extraction (P / R / F1) |    100.0% |                    P=100.0%, R=100.0% |
| Zero-Skill Leak Rate          |      0.0% | 0/3 zero-skill top-5 matches > 0% fit |
| Forbidden Role Bias Rate      |      0.0% |        0/15 non-AI CVs triggered bias |
| Mean Match Latency            | 2720.3 ms |          p50=2715.3 ms, p95=2847.2 ms |

### 5.1 CV Benchmark by Candidate Track

| Track            | CVs | Role Hit@5 | Mean Skill F1 | Forbidden Bias Rate |
| :--------------- | --: | ---------: | ------------: | ------------------: |
| AI/ML Engineer   |   3 |     100.0% |        100.0% |                0.0% |
| Data Scientist   |   2 |     100.0% |        100.0% |                0.0% |
| Backend Python   |   3 |     100.0% |        100.0% |                0.0% |
| Frontend React   |   2 |     100.0% |        100.0% |                0.0% |
| DevOps/Cloud     |   2 |     100.0% |        100.0% |                0.0% |
| Data Engineer    |   2 |     100.0% |        100.0% |                0.0% |
| QA               |   2 |     100.0% |        100.0% |                0.0% |
| Security         |   2 |     100.0% |        100.0% |                0.0% |
| Product/Non-tech |   2 |      50.0% |        100.0% |                0.0% |
