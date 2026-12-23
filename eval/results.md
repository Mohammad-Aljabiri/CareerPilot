# CareerPilot: Retrieval Architecture Evaluation Report

- **Run Timestamp**: 2026-12-15 19:49:55 UTC
- **Git Commit**: `cefc7f5`
- **Vector Index**: `career_pilot_jobs` (server mode, 35,963 indexed chunks)
- **Queries**: 90 total (60 Easy, 30 Hard)
- **Strict Query Rule**: 86 queries with >=1 score-2 target; 4 zero-strict queries excluded from strict metrics (`q23`, `q36`, `q57`, `h23`)
- **Label Provenance**: Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.
- **Automated-Judge Limitation (Cross-Model Agreement)**: 300 sampled pairs (seed 42), `gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite` -> 72.00% exact agreement, quadratic weighted kappa = 0.6815 (below 0.70 threshold; linear weighted kappa = 0.6029, unweighted kappa = 0.5424). Reported retrieval metrics reflect automated LLM judgments rather than human-audited ground truth.
- **Ratings Reused**: 9,050 labels across 90 queries (gemini-3.1-flash-lite)
- **Runtime Config**: `rrf_sparse_weight=3.0`, `rrf_dense_weight=1.0`, `rerank_max_length=192`, `rerank_dtype=torch.float32`, `device=cuda`
- **Default Retrieval Config**: `hybrid_reranker (rrf=3:1, prefetch=15, max_chunks_per_job=1, dtype=torch.float32, max_length=192, device=cuda)`

## 1. Live Production Pipeline Evaluation (Job-Level Primary)

Evaluated end-to-end comparing the updated production pipeline (`3:1` Sparse:Dense RRF + BGEReranker at `max_length=192`, `torch.float32`, `top_k=10`, `prefetch_limit=15`, `max_chunks_per_job=1`) against the prior `1:1 Hybrid RRF` baseline.

| Split                    | Pipeline                             | Job nDCG@10 (95% CI)    | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 | Chunk nDCG@10 | Chunk Strict P@5 | Chunk Unjudged@10 |
| :----------------------- | :----------------------------------- | ----------------------: | ----------------------: | -----------------------: | --------------: | ------------: | ---------------: | ----------------: |
| Combined (90 / N_str=86) | Hybrid RRF (1:1 Baseline)            | 0.5783 [0.5383, 0.6180] |  39.5% [0.3349, 0.4581] |   82.0% [0.7644, 0.8711] |            0.0% |        0.4986 |            32.6% |              0.0% |
| Combined (90 / N_str=86) | **Hybrid + Reranker (3:1, len=192)** | 0.6049 [0.5636, 0.6463] |  47.9% [0.4116, 0.5465] |   87.3% [0.8289, 0.9133] |            0.0% |        0.5612 |            42.8% |              0.0% |
| Easy (60 / N_str=57)     | Hybrid RRF (1:1 Baseline)            | 0.6595 [0.6237, 0.6954] |  48.8% [0.4175, 0.5614] |   91.0% [0.8600, 0.9533] |            0.0% |        0.5837 |            41.8% |              0.0% |
| Easy (60 / N_str=57)     | **Hybrid + Reranker (3:1, len=192)** | 0.6762 [0.6334, 0.7188] |  59.0% [0.5123, 0.6667] |   95.0% [0.9133, 0.9800] |            0.0% |        0.6444 |            53.7% |              0.0% |
| Hard (30 / N_str=29)     | Hybrid RRF (1:1 Baseline)            | 0.4158 [0.3536, 0.4838] |  21.4% [0.1310, 0.2966] |   64.0% [0.5400, 0.7333] |            0.0% |        0.3285 |            14.5% |              0.0% |
| Hard (30 / N_str=29)     | **Hybrid + Reranker (3:1, len=192)** | 0.4625 [0.3996, 0.5254] |  26.2% [0.1724, 0.3517] |   72.0% [0.6267, 0.8067] |            0.0% |        0.3948 |            21.4% |              0.0% |

- **Live Pipeline Latency Delta (Production vs 1:1 Hybrid RRF Baseline)**: p50 `753.52 ms` vs `110.22 ms` (`+643.30 ms`), p95 `767.01 ms` vs `124.21 ms` (`+642.80 ms`).

### Live Pipeline Paired Bootstrap Tests (10,000 resamples, seed 42)

- **Combined**: Job nDCG@10: +0.0267 [-0.0005, 0.0541] (p=0.0547, ns, N=90); Job Strict P@5: +0.0837 [0.0372, 0.1302] (p=0.0003, sig, N=86); Job Lenient P@5: +0.0533 [0.0178, 0.0911] (p=0.0055, sig, N=90)
- **Easy**: Job nDCG@10: +0.0167 [-0.0136, 0.0459] (p=0.2635, ns, N=60); Job Strict P@5: +0.1018 [0.0456, 0.1579] (p=0.0005, sig, N=57); Job Lenient P@5: +0.0400 [0.0067, 0.0767] (p=0.0230, sig, N=60)
- **Hard**: Job nDCG@10: +0.0466 [-0.0072, 0.1051] (p=0.1053, ns, N=30); Job Strict P@5: +0.0483 [-0.0276, 0.1310] (p=0.2479, ns, N=29); Job Lenient P@5: +0.0800 [-0.0067, 0.1667] (p=0.0780, ns, N=30)

## 2. Chunk-Level Architecture Ablation

### Combined Split (N=90, N_strict=86)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   70.7% / 22.8% | 0.4185 | 0.4122 [0.371, 0.455] |     0.4927 |           23.8% |        0.0% |    112.6 |    123.0 |
| Sparse-only (BGE-M3 Lexical)       |   78.0% / 35.8% | 0.5172 | 0.4940 [0.450, 0.539] |     0.5409 |           39.7% |        0.0% |    106.7 |    122.1 |
| Hybrid RRF (Dense + Sparse Fusion) |   78.0% / 31.9% | 0.4957 | 0.4884 [0.448, 0.531] |     0.5766 |           35.9% |        0.0% |    109.5 |    120.9 |
| Hybrid + Reranker (Cross-Encoder)  |   87.3% / 44.2% | 0.6195 | 0.5799 [0.540, 0.623] |     0.6685 |           30.9% |        0.0% |    753.5 |    767.0 |

### Easy Split (N=60, N_strict=57)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   77.3% / 28.1% | 0.4729 | 0.4658 [0.414, 0.512] |     0.6142 |           26.3% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   91.0% / 47.7% | 0.6294 | 0.5895 [0.549, 0.632] |     0.6575 |           41.6% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   87.3% / 41.4% | 0.5830 | 0.5666 [0.525, 0.607] |     0.7160 |           40.3% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   95.7% / 55.4% | 0.7094 | 0.6550 [0.611, 0.702] |     0.7806 |           33.8% |        0.0% |        — |        — |

### Hard Split (N=30, N_strict=29)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   57.3% / 12.4% | 0.3098 | 0.3050 [0.256, 0.354] |     0.2538 |           18.8% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   52.0% / 12.4% | 0.2929 | 0.3029 [0.244, 0.364] |     0.3116 |           35.8% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   59.3% / 13.1% | 0.3212 | 0.3320 [0.278, 0.393] |     0.3025 |           27.2% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   70.7% / 22.1% | 0.4397 | 0.4296 [0.371, 0.485] |     0.4481 |           25.3% |        0.0% |        — |        — |

### Paired Bootstrap Tests (Combined Split)

| Comparison                      | Metric     | Delta   | 95% CI             | p-value | Significant | N  |
| :------------------------------ | :--------- | ------: | -----------------: | ------: | ----------: | -: |
| Hybrid+Reranker vs. Hybrid RRF  | nDCG@10    | +0.0915 |   [0.0659, 0.1179] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict MRR | +0.0919 |   [0.0163, 0.1685] |  0.0177 |         Yes | 86 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict P@5 | +0.1233 |   [0.0744, 0.1721] |  0.0000 |         Yes | 86 |
| Hybrid+Reranker vs. Sparse-only | nDCG@10    | +0.0859 |   [0.0644, 0.1080] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Sparse-only | Strict MRR | +0.1276 |   [0.0517, 0.2045] |  0.0013 |         Yes | 86 |
| Hybrid+Reranker vs. Sparse-only | Strict P@5 | +0.0837 |   [0.0372, 0.1279] |  0.0003 |         Yes | 86 |
| Hybrid RRF vs. Sparse-only      | nDCG@10    | -0.0056 |  [-0.0286, 0.0168] |  0.6361 |          No | 90 |
| Hybrid RRF vs. Sparse-only      | Strict MRR | +0.0357 |  [-0.0244, 0.0964] |  0.2562 |          No | 86 |
| Hybrid RRF vs. Sparse-only      | Strict P@5 | -0.0395 | [-0.0767, -0.0023] |  0.0373 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | nDCG@10    | +0.0762 |   [0.0485, 0.1036] |  0.0000 |         Yes | 90 |
| Hybrid RRF vs. Dense-only       | Strict MRR | +0.0839 |   [0.0208, 0.1503] |  0.0100 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | Strict P@5 | +0.0907 |   [0.0512, 0.1279] |  0.0000 |         Yes | 86 |

## 3. Measured End-to-End Latency Breakdown

Measured on `cuda` (`torch.float32`, `max_length=192`, 3 warmup queries, 90 timed queries):

- **Encoding**: 84.76 ms
- **Qdrant Search**: 18.58 ms
- **Reranking**: 645.36 ms
- **Total**: mean 748.83 ms (p50 = 753.52 ms, p95 = 767.01 ms)

## 4. Extra Ablations

### 4.1 RRF Sparse:Dense Weighting

| Configuration                 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :---------------------------- | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Hybrid RRF (1:1 Sparse:Dense) |  0.4884 |     0.5766 |      31.9% |        0.0% |    109.5 |    120.9 |
| Hybrid RRF (2:1 Sparse:Dense) |  0.5064 |     0.5888 |      34.4% |        0.0% |    108.9 |    122.8 |
| Hybrid RRF (3:1 Sparse:Dense) |  0.5103 |     0.5857 |      36.0% |        0.0% |    108.7 |    124.0 |

### 4.2 Reranker Candidate Depth (10 / 15 / 20 / 50)

| Split    | Depth    | N / N_str | nDCG@5 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :------- | :------- | --------: | -----: | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Combined | Depth 10 |   90 / 86 | 0.6070 |  0.5399 |     0.6501 |      42.3% |        0.0% |    549.2 |    556.3 |
| Combined | Depth 15 |   90 / 86 | 0.6195 |  0.5799 |     0.6685 |      44.2% |        0.0% |    763.9 |    771.2 |
| Combined | Depth 20 |   90 / 86 | 0.6269 |  0.5934 |     0.6801 |      45.1% |        0.0% |    977.5 |    985.8 |
| Combined | Depth 50 |   90 / 86 | 0.6099 |  0.5805 |     0.6401 |      44.6% |        6.7% |   2368.9 |   2379.0 |
| Easy     | Depth 10 |   60 / 57 | 0.7028 |  0.6229 |     0.7711 |      53.7% |        0.0% |        — |        — |
| Easy     | Depth 15 |   60 / 57 | 0.7094 |  0.6550 |     0.7806 |      55.4% |        0.0% |        — |        — |
| Easy     | Depth 20 |   60 / 57 | 0.7189 |  0.6651 |     0.8011 |      57.2% |        0.0% |        — |        — |
| Easy     | Depth 50 |   60 / 57 | 0.6926 |  0.6489 |     0.7448 |      56.8% |        5.7% |        — |        — |
| Hard     | Depth 10 |   30 / 29 | 0.4155 |  0.3741 |     0.4124 |      20.0% |        0.0% |        — |        — |
| Hard     | Depth 15 |   30 / 29 | 0.4397 |  0.4296 |     0.4481 |      22.1% |        0.0% |        — |        — |
| Hard     | Depth 20 |   30 / 29 | 0.4428 |  0.4499 |     0.4424 |      21.4% |        0.0% |        — |        — |
| Hard     | Depth 50 |   30 / 29 | 0.4445 |  0.4438 |     0.4342 |      20.7% |        8.7% |        — |        — |

### 4.3 First-Stage Retriever Comparison (Rerank Depth 15)

| Pipeline                                             | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 |
| :--------------------------------------------------- | ------: | ---------: | ---------: | ----------: |
| Dense -> Rerank (Depth 15, FP32, len=192)            |  0.4907 |     0.5843 |      33.5% |        0.0% |
| Sparse -> Rerank (Depth 15, FP32, len=192)           |  0.5785 |     0.6764 |      44.0% |        0.0% |
| Hybrid RRF (1:1) -> Rerank (Depth 15, FP32, len=192) |  0.5659 |     0.6602 |      41.2% |        0.0% |
| Hybrid RRF (3:1) -> Rerank (Depth 15, FP32, len=192) |  0.5799 |     0.6685 |      44.2% |        0.0% |

## 5. CV Matching Benchmark (Phase 2)

- **Status**: `evaluated` (25 synthetic candidate profiles, With BGEReranker (Production Parity))
- **Evaluated At**: 2026-12-23 18:53:56 UTC
- **Runtime Config**: `device=cuda`, `reranker_dtype=torch.float32`, `reranker_max_length=192`
- **Benchmark Scope**: The 25-CV suite is a synthetic regression benchmark; `mean_skill_precision`/`recall`/`f1` serve as a canonical taxonomy extraction sanity check, distinct from real-world candidate generalization.

| Metric                        | Value     | Details                                       |
| :---------------------------- | --------: | --------------------------------------------: |
| Role Hit@5                    |    100.0% |                                        25 CVs |
| Skill Extraction (P / R / F1) |     95.0% |                              P=95.4%, R=94.6% |
| Zero-Skill Leak Rate          |      0.0% |         0/1 zero-skill top-5 matches > 0% fit |
| Forbidden Role Bias Rate      |      0.0% |                0/18 non-AI CVs triggered bias |
| Seniority Mismatch@5          |      0.0% | 0/25 senior top-5 roles for 5 entry-level CVs |
| Mean Match Latency            | 4571.6 ms |                 p50=3385.4 ms, p95=12862.4 ms |

### 5.1 CV Benchmark by Candidate Track

| Track            | CVs | Role Hit@5 | Mean Skill F1 | Forbidden Bias Rate |
| :--------------- | --: | ---------: | ------------: | ------------------: |
| AI/ML Engineer   |   4 |     100.0% |         97.4% |                0.0% |
| Data Scientist   |   3 |     100.0% |        100.0% |                0.0% |
| Backend Python   |   4 |     100.0% |        100.0% |                0.0% |
| Frontend React   |   3 |     100.0% |         95.2% |                0.0% |
| DevOps/Cloud     |   2 |     100.0% |        100.0% |                0.0% |
| Data Engineer    |   3 |     100.0% |        100.0% |                0.0% |
| QA               |   2 |     100.0% |        100.0% |                0.0% |
| Security         |   2 |     100.0% |        100.0% |                0.0% |
| Product/Non-tech |   2 |     100.0% |         50.0% |                0.0% |
