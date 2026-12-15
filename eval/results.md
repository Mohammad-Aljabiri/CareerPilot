# CareerPilot: Retrieval Architecture Evaluation Report

- **Run Timestamp**: 2026-12-15 14:17:02 UTC
- **Git Commit**: `30c01ae`
- **Vector Index**: `career_pilot_jobs` (server mode, 35,963 indexed chunks)
- **Queries**: 90 total (60 Easy, 30 Hard)
- **Strict Query Rule**: 85 queries with >=1 score-2 target; 5 zero-strict queries excluded from strict metrics (`q23`, `q36`, `q57`, `h23`, `h26`)
- **Label Provenance**: Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.
- **Judge Consistency Audit**: 300 pairs (seed 42), `gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite` -> 72.00% exact agreement, quadratic weighted kappa = 0.6815
- **Ratings Reused**: 7,449 labels across 90 queries (gemini-3.1-flash-lite)
- **Default Retrieval Config**: `hybrid_reranker (prefetch=15, max_chunks_per_job=1, dtype=torch.float32, max_length=192)`

## 1. Live Production Pipeline Evaluation (Job-Level Primary)

Evaluated end-to-end with `top_k=10`, `prefetch_limit=15`, `max_chunks_per_job=1`, `torch.float32`, `max_length=192`.

| Split                    | Pipeline                        | Job nDCG@10 (95% CI)    | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 | Chunk nDCG@10 | Chunk Strict P@5 |
| :----------------------- | :------------------------------ | ----------------------: | ----------------------: | -----------------------: | --------------: | ------------: | ---------------: |
| Combined (90 / N_str=85) | Hybrid RRF (Baseline)           | 0.4949 [0.4407, 0.5494] |  34.8% [0.2847, 0.4118] |   67.8% [0.5978, 0.7534] |           33.9% |        0.4342 |            29.9% |
| Combined (90 / N_str=85) | **Hybrid + Reranker (Default)** | 0.5115 [0.4561, 0.5670] |  42.8% [0.3600, 0.4988] |   70.4% [0.6267, 0.7800] |           32.7% |        0.4780 |            38.1% |
| Easy (60 / N_str=57)     | Hybrid RRF (Baseline)           | 0.6547 [0.6196, 0.6903] |  47.7% [0.4035, 0.5509] |   91.0% [0.8600, 0.9533] |           10.8% |        0.5842 |            42.1% |
| Easy (60 / N_str=57)     | **Hybrid + Reranker (Default)** | 0.6708 [0.6346, 0.7068] |  57.5% [0.5052, 0.6456] |   94.3% [0.9067, 0.9733] |            9.1% |        0.6353 |            51.9% |
| Hard (30 / N_str=28)     | Hybrid RRF (Baseline)           | 0.1754 [0.1243, 0.2287] |   8.6% [0.0357, 0.1429] |   21.3% [0.1400, 0.2933] |           80.0% |        0.1340 |             5.0% |
| Hard (30 / N_str=28)     | **Hybrid + Reranker (Default)** | 0.1930 [0.1380, 0.2496] |  12.9% [0.0714, 0.1857] |   22.7% [0.1467, 0.3133] |           78.6% |        0.1635 |            10.0% |

### Live Pipeline Paired Bootstrap Tests (10,000 resamples, seed 42)

- **Combined**: Job nDCG@10: +0.0166 [-0.0057, 0.0385] (p=0.1398, ns, N=90); Job Strict P@5: +0.0800 [0.0424, 0.1200] (p=0.0001, sig, N=85); Job Lenient P@5: +0.0267 [-0.0022, 0.0578] (p=0.0864, ns, N=90)
- **Easy**: Job nDCG@10: +0.0161 [-0.0112, 0.0409] (p=0.2202, ns, N=60); Job Strict P@5: +0.0982 [0.0456, 0.1509] (p=0.0002, sig, N=57); Job Lenient P@5: +0.0333 [0.0000, 0.0700] (p=0.0490, sig, N=60)
- **Hard**: Job nDCG@10: +0.0176 [-0.0233, 0.0570] (p=0.3878, ns, N=30); Job Strict P@5: +0.0429 [0.0000, 0.0857] (p=0.0508, ns, N=28); Job Lenient P@5: +0.0133 [-0.0467, 0.0733] (p=0.6353, ns, N=30)

## 2. Chunk-Level Architecture Ablation

### Combined Split (N=90, N_strict=85)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   58.2% / 20.7% | 0.3584 | 0.3593 [0.312, 0.409] |     0.4698 |           24.1% |       21.8% |    113.8 |    124.6 |
| Sparse-only (BGE-M3 Lexical)       |   66.7% / 33.7% | 0.4557 | 0.4343 [0.380, 0.488] |     0.4907 |           38.5% |       23.3% |    106.6 |    123.0 |
| Hybrid RRF (Dense + Sparse Fusion) |   64.2% / 29.6% | 0.4343 | 0.4302 [0.380, 0.482] |     0.5573 |           37.4% |       22.3% |    110.5 |    122.7 |
| Hybrid + Reranker (Cross-Encoder)  |   70.4% / 38.6% | 0.5177 | 0.4892 [0.433, 0.544] |     0.5904 |           27.2% |       22.3% |    755.7 |    820.8 |

### Easy Split (N=60, N_strict=57)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   77.3% / 28.1% | 0.4740 | 0.4698 [0.419, 0.517] |     0.6142 |           29.3% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   91.0% / 47.7% | 0.6312 | 0.5941 [0.554, 0.636] |     0.6575 |           46.0% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   87.0% / 41.0% | 0.5895 | 0.5767 [0.535, 0.617] |     0.7418 |           44.5% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   95.0% / 53.7% | 0.7012 | 0.6503 [0.611, 0.691] |     0.7681 |           34.9% |        0.0% |        — |        — |

### Hard Split (N=30, N_strict=28)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |    20.0% / 5.7% | 0.1273 | 0.1385 [0.090, 0.197] |     0.1758 |           13.7% |       65.3% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |    18.0% / 5.0% | 0.1049 | 0.1148 [0.078, 0.152] |     0.1510 |           23.1% |       70.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |    18.7% / 6.4% | 0.1240 | 0.1371 [0.100, 0.178] |     0.1819 |           23.0% |       67.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |    21.3% / 7.9% | 0.1506 | 0.1669 [0.115, 0.225] |     0.2286 |           11.4% |       67.0% |        — |        — |

### Paired Bootstrap Tests (Combined Split)

| Comparison                      | Metric     | Delta   | 95% CI             | p-value | Significant | N  |
| :------------------------------ | :--------- | ------: | -----------------: | ------: | ----------: | -: |
| Hybrid+Reranker vs. Hybrid RRF  | nDCG@10    | +0.0590 |   [0.0364, 0.0824] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict MRR | +0.0331 |  [-0.0479, 0.1139] |  0.4224 |          No | 85 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict P@5 | +0.0894 |   [0.0424, 0.1365] |  0.0002 |         Yes | 85 |
| Hybrid+Reranker vs. Sparse-only | nDCG@10    | +0.0548 |   [0.0321, 0.0788] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Sparse-only | Strict MRR | +0.0997 |   [0.0217, 0.1777] |  0.0115 |         Yes | 85 |
| Hybrid+Reranker vs. Sparse-only | Strict P@5 | +0.0494 |   [0.0094, 0.0894] |  0.0152 |         Yes | 85 |
| Hybrid RRF vs. Sparse-only      | nDCG@10    | -0.0042 |  [-0.0259, 0.0177] |  0.7142 |          No | 90 |
| Hybrid RRF vs. Sparse-only      | Strict MRR | +0.0667 |   [0.0016, 0.1340] |  0.0473 |         Yes | 85 |
| Hybrid RRF vs. Sparse-only      | Strict P@5 | -0.0400 | [-0.0776, -0.0024] |  0.0435 |         Yes | 85 |
| Hybrid RRF vs. Dense-only       | nDCG@10    | +0.0708 |   [0.0437, 0.0976] |  0.0000 |         Yes | 90 |
| Hybrid RRF vs. Dense-only       | Strict MRR | +0.0876 |   [0.0236, 0.1559] |  0.0090 |         Yes | 85 |
| Hybrid RRF vs. Dense-only       | Strict P@5 | +0.0894 |   [0.0565, 0.1247] |  0.0000 |         Yes | 85 |

## 3. Measured End-to-End Latency Breakdown

Measured on `cuda` (`torch.float32`, `max_length=192`, 3 warmup queries, 90 timed queries):

- **Encoding**: 86.50 ms
- **Qdrant Search**: 20.57 ms
- **Reranking**: 653.13 ms
- **Total**: mean 760.34 ms (p50 = 755.67 ms, p95 = 820.83 ms)

## 4. Extra Ablations

### 4.1 RRF Sparse:Dense Weighting

| Configuration                 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :---------------------------- | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Hybrid RRF (1:1 Sparse:Dense) |  0.4302 |     0.5573 |      29.6% |       22.3% |    110.5 |    122.7 |
| Hybrid RRF (2:1 Sparse:Dense) |  0.4436 |     0.5535 |      32.5% |       22.9% |    108.6 |    124.8 |
| Hybrid RRF (3:1 Sparse:Dense) |  0.4467 |     0.5436 |      34.4% |       23.1% |    113.1 |    124.5 |

### 4.2 Reranker Candidate Depth (10 / 15 / 20 / 50)

| Split    | Depth    | N / N_str | nDCG@5 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :------- | :------- | --------: | -----: | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Combined | Depth 10 |   90 / 85 | 0.5160 |  0.4573 |     0.6012 |      37.6% |       22.3% |    551.4 |    605.0 |
| Combined | Depth 15 |   90 / 85 | 0.5177 |  0.4892 |     0.5904 |      38.6% |       22.3% |    764.8 |    822.0 |
| Combined | Depth 20 |   90 / 85 | 0.5310 |  0.5082 |     0.5820 |      40.7% |       22.4% |    979.7 |   1051.1 |
| Combined | Depth 50 |   90 / 85 | 0.4807 |  0.4692 |     0.5551 |      36.5% |       31.4% |   2371.7 |   2540.1 |
| Easy     | Depth 10 |   60 / 57 | 0.6944 |  0.6107 |     0.7836 |      51.9% |        0.0% |        — |        — |
| Easy     | Depth 15 |   60 / 57 | 0.7012 |  0.6503 |     0.7681 |      53.7% |        0.0% |        — |        — |
| Easy     | Depth 20 |   60 / 57 | 0.7177 |  0.6712 |     0.7569 |      56.5% |        0.0% |        — |        — |
| Easy     | Depth 50 |   60 / 57 | 0.6399 |  0.6137 |     0.7201 |      50.5% |       12.7% |        — |        — |
| Hard     | Depth 10 |   30 / 28 | 0.1592 |  0.1506 |     0.2298 |       8.6% |       67.0% |        — |        — |
| Hard     | Depth 15 |   30 / 28 | 0.1506 |  0.1669 |     0.2286 |       7.9% |       67.0% |        — |        — |
| Hard     | Depth 20 |   30 / 28 | 0.1576 |  0.1821 |     0.2258 |       8.6% |       67.3% |        — |        — |
| Hard     | Depth 50 |   30 / 28 | 0.1623 |  0.1803 |     0.2193 |       7.9% |       69.0% |        — |        — |

### 4.3 First-Stage Retriever Comparison (Rerank Depth 15)

| Pipeline                                       | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 |
| :--------------------------------------------- | ------: | ---------: | ---------: | ----------: |
| Dense -> Rerank (Depth 15, FP32, len=192)      |  0.4263 |     0.5584 |      31.8% |       21.9% |
| Sparse -> Rerank (Depth 15, FP32, len=192)     |  0.4898 |     0.6008 |      39.1% |       24.4% |
| Hybrid RRF -> Rerank (Depth 15, FP32, len=192) |  0.4892 |     0.5904 |      38.6% |       22.3% |

## 5. CV Matching Evaluation Status

- **Status**: `not_evaluated`
- **Note**: Phase 2 CV matching evaluation has not been re-run against the full index; no synthetic or unvalidated numbers are reported.
