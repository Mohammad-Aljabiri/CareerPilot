# CareerPilot: Retrieval Architecture Evaluation Report

- **Run Timestamp**: 2026-12-15 15:08:52 UTC
- **Git Commit**: `f4c52d6`
- **Vector Index**: `career_pilot_jobs` (server mode, 35,963 indexed chunks)
- **Queries**: 90 total (60 Easy, 30 Hard)
- **Strict Query Rule**: 86 queries with >=1 score-2 target; 4 zero-strict queries excluded from strict metrics (`q23`, `q36`, `q57`, `h23`)
- **Label Provenance**: Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.
- **Judge Consistency Audit**: 300 pairs (seed 42), `gemini-3.1-flash-lite` vs `gemini-3.5-flash-lite` -> 72.00% exact agreement, quadratic weighted kappa = 0.6815
- **Ratings Reused**: 9,050 labels across 90 queries (gemini-3.1-flash-lite)
- **Default Retrieval Config**: `hybrid_reranker (prefetch=15, max_chunks_per_job=1, dtype=torch.float32, max_length=192)`

## 1. Live Production Pipeline Evaluation (Job-Level Primary)

Evaluated end-to-end with `top_k=10`, `prefetch_limit=15`, `max_chunks_per_job=1`, `torch.float32`, `max_length=192`.

| Split                    | Pipeline                        | Job nDCG@10 (95% CI)    | Job Strict P@5 (95% CI) | Job Lenient P@5 (95% CI) | Job Unjudged@10 | Chunk nDCG@10 | Chunk Strict P@5 |
| :----------------------- | :------------------------------ | ----------------------: | ----------------------: | -----------------------: | --------------: | ------------: | ---------------: |
| Combined (90 / N_str=86) | Hybrid RRF (Baseline)           | 0.5739 [0.5336, 0.6136] |  38.8% [0.3256, 0.4512] |   81.3% [0.7578, 0.8667] |            0.0% |        0.4947 |            31.9% |
| Combined (90 / N_str=86) | **Hybrid + Reranker (Default)** | 0.5986 [0.5605, 0.6371] |  47.2% [0.4070, 0.5372] |   86.9% [0.8267, 0.9089] |            0.0% |        0.5496 |            41.2% |
| Easy (60 / N_str=57)     | Hybrid RRF (Baseline)           | 0.6556 [0.6195, 0.6922] |  49.1% [0.4175, 0.5649] |   91.0% [0.8600, 0.9533] |            0.0% |        0.5794 |            42.1% |
| Easy (60 / N_str=57)     | **Hybrid + Reranker (Default)** | 0.6683 [0.6306, 0.7060] |  57.5% [0.5052, 0.6456] |   94.3% [0.9067, 0.9733] |            0.0% |        0.6302 |            51.9% |
| Hard (30 / N_str=29)     | Hybrid RRF (Baseline)           | 0.4105 [0.3471, 0.4786] |  18.6% [0.1103, 0.2690] |   62.0% [0.5200, 0.7200] |            0.0% |        0.3254 |            11.7% |
| Hard (30 / N_str=29)     | **Hybrid + Reranker (Default)** | 0.4594 [0.3995, 0.5225] |  26.9% [0.1793, 0.3655] |   72.0% [0.6400, 0.8000] |            0.0% |        0.3885 |            20.0% |

### Live Pipeline Paired Bootstrap Tests (10,000 resamples, seed 42)

- **Combined**: Job nDCG@10: +0.0247 [0.0023, 0.0471] (p=0.0323, sig, N=90); Job Strict P@5: +0.0837 [0.0419, 0.1256] (p=0.0002, sig, N=86); Job Lenient P@5: +0.0556 [0.0200, 0.0933] (p=0.0041, sig, N=90)
- **Easy**: Job nDCG@10: +0.0126 [-0.0137, 0.0370] (p=0.3282, ns, N=60); Job Strict P@5: +0.0842 [0.0281, 0.1404] (p=0.0038, sig, N=57); Job Lenient P@5: +0.0333 [0.0000, 0.0700] (p=0.0490, sig, N=60)
- **Hard**: Job nDCG@10: +0.0489 [0.0055, 0.0928] (p=0.0284, sig, N=30); Job Strict P@5: +0.0828 [0.0207, 0.1448] (p=0.0124, sig, N=29); Job Lenient P@5: +0.1000 [0.0200, 0.1867] (p=0.0236, sig, N=30)

## 2. Chunk-Level Architecture Ablation

### Combined Split (N=90, N_strict=86)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   70.7% / 22.8% | 0.4185 | 0.4122 [0.371, 0.455] |     0.4927 |           23.8% |        0.0% |    113.8 |    124.6 |
| Sparse-only (BGE-M3 Lexical)       |   78.0% / 35.8% | 0.5172 | 0.4940 [0.450, 0.539] |     0.5409 |           39.7% |        0.0% |    106.6 |    123.0 |
| Hybrid RRF (Dense + Sparse Fusion) |   77.3% / 31.9% | 0.5010 | 0.4940 [0.453, 0.535] |     0.5991 |           35.8% |        0.0% |    110.5 |    122.7 |
| Hybrid + Reranker (Cross-Encoder)  |   86.2% / 41.6% | 0.6049 | 0.5653 [0.528, 0.606] |     0.6587 |           27.3% |        0.0% |    755.7 |    820.8 |

### Easy Split (N=60, N_strict=57)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   77.3% / 28.1% | 0.4729 | 0.4658 [0.414, 0.512] |     0.6142 |           26.3% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   91.0% / 47.7% | 0.6294 | 0.5895 [0.549, 0.632] |     0.6575 |           41.6% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   87.0% / 41.0% | 0.5875 | 0.5718 [0.529, 0.612] |     0.7418 |           40.3% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   95.0% / 53.7% | 0.6998 | 0.6452 [0.605, 0.687] |     0.7681 |           31.7% |        0.0% |        — |        — |

### Hard Split (N=30, N_strict=29)

| System                             | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)      | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 (ms) | p95 (ms) |
| :--------------------------------- | --------------: | -----: | --------------------: | ---------: | --------------: | ----------: | -------: | -------: |
| Dense-only (BGE-M3 Dense)          |   57.3% / 12.4% | 0.3098 | 0.3050 [0.256, 0.354] |     0.2538 |           18.8% |        0.0% |        — |        — |
| Sparse-only (BGE-M3 Lexical)       |   52.0% / 12.4% | 0.2929 | 0.3029 [0.244, 0.364] |     0.3116 |           35.8% |        0.0% |        — |        — |
| Hybrid RRF (Dense + Sparse Fusion) |   58.0% / 13.8% | 0.3280 | 0.3383 [0.282, 0.402] |     0.3186 |           27.0% |        0.0% |        — |        — |
| Hybrid + Reranker (Cross-Encoder)  |   68.7% / 17.9% | 0.4149 | 0.4054 [0.349, 0.461] |     0.4437 |           18.6% |        0.0% |        — |        — |

### Paired Bootstrap Tests (Combined Split)

| Comparison                      | Metric     | Delta   | 95% CI             | p-value | Significant | N  |
| :------------------------------ | :--------- | ------: | -----------------: | ------: | ----------: | -: |
| Hybrid+Reranker vs. Hybrid RRF  | nDCG@10    | +0.0713 |   [0.0479, 0.0953] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict MRR | +0.0597 |  [-0.0244, 0.1430] |  0.1641 |          No | 86 |
| Hybrid+Reranker vs. Hybrid RRF  | Strict P@5 | +0.0977 |   [0.0488, 0.1465] |  0.0001 |         Yes | 86 |
| Hybrid+Reranker vs. Sparse-only | nDCG@10    | +0.0713 |   [0.0506, 0.0919] |  0.0000 |         Yes | 90 |
| Hybrid+Reranker vs. Sparse-only | Strict MRR | +0.1178 |   [0.0382, 0.1988] |  0.0044 |         Yes | 86 |
| Hybrid+Reranker vs. Sparse-only | Strict P@5 | +0.0581 |   [0.0163, 0.0977] |  0.0072 |         Yes | 86 |
| Hybrid RRF vs. Sparse-only      | nDCG@10    | +0.0000 |  [-0.0230, 0.0226] |  0.9994 |          No | 90 |
| Hybrid RRF vs. Sparse-only      | Strict MRR | +0.0582 |  [-0.0056, 0.1232] |  0.0774 |          No | 86 |
| Hybrid RRF vs. Sparse-only      | Strict P@5 | -0.0395 | [-0.0791, -0.0000] |  0.0491 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | nDCG@10    | +0.0817 |   [0.0536, 0.1097] |  0.0000 |         Yes | 90 |
| Hybrid RRF vs. Dense-only       | Strict MRR | +0.1064 |   [0.0408, 0.1747] |  0.0021 |         Yes | 86 |
| Hybrid RRF vs. Dense-only       | Strict P@5 | +0.0907 |   [0.0535, 0.1279] |  0.0000 |         Yes | 86 |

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
| Hybrid RRF (1:1 Sparse:Dense) |  0.4940 |     0.5991 |      31.9% |        0.0% |    110.5 |    122.7 |
| Hybrid RRF (2:1 Sparse:Dense) |  0.5085 |     0.5943 |      34.4% |        0.0% |    108.6 |    124.8 |
| Hybrid RRF (3:1 Sparse:Dense) |  0.5098 |     0.5854 |      36.0% |        0.0% |    113.1 |    124.5 |

### 4.2 Reranker Candidate Depth (10 / 15 / 20 / 50)

| Split    | Depth    | N / N_str | nDCG@5 | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 | p50 (ms) | p95 (ms) |
| :------- | :------- | --------: | -----: | ------: | ---------: | ---------: | ----------: | -------: | -------: |
| Combined | Depth 10 |   90 / 86 | 0.5968 |  0.5288 |     0.6697 |      40.0% |        0.0% |    551.4 |    605.0 |
| Combined | Depth 15 |   90 / 86 | 0.6049 |  0.5653 |     0.6587 |      41.6% |        0.0% |    764.8 |    822.0 |
| Combined | Depth 20 |   90 / 86 | 0.6189 |  0.5865 |     0.6558 |      44.4% |        0.0% |    979.7 |   1051.1 |
| Combined | Depth 50 |   90 / 86 | 0.6300 |  0.6116 |     0.6476 |      45.4% |        0.0% |   2371.7 |   2540.1 |
| Easy     | Depth 10 |   60 / 57 | 0.6930 |  0.6061 |     0.7836 |      51.9% |        0.0% |        — |        — |
| Easy     | Depth 15 |   60 / 57 | 0.6998 |  0.6452 |     0.7681 |      53.7% |        0.0% |        — |        — |
| Easy     | Depth 20 |   60 / 57 | 0.7163 |  0.6661 |     0.7569 |      56.5% |        0.0% |        — |        — |
| Easy     | Depth 50 |   60 / 57 | 0.7041 |  0.6763 |     0.7527 |      56.8% |        0.0% |        — |        — |
| Hard     | Depth 10 |   30 / 29 | 0.4044 |  0.3742 |     0.4458 |      16.6% |        0.0% |        — |        — |
| Hard     | Depth 15 |   30 / 29 | 0.4149 |  0.4054 |     0.4437 |      17.9% |        0.0% |        — |        — |
| Hard     | Depth 20 |   30 / 29 | 0.4242 |  0.4271 |     0.4570 |      20.7% |        0.0% |        — |        — |
| Hard     | Depth 50 |   30 / 29 | 0.4817 |  0.4822 |     0.4409 |      22.8% |        0.0% |        — |        — |

### 4.3 First-Stage Retriever Comparison (Rerank Depth 15)

| Pipeline                                       | nDCG@10 | Strict MRR | Strict P@5 | Unjudged@10 |
| :--------------------------------------------- | ------: | ---------: | ---------: | ----------: |
| Dense -> Rerank (Depth 15, FP32, len=192)      |  0.4907 |     0.5843 |      33.5% |        0.0% |
| Sparse -> Rerank (Depth 15, FP32, len=192)     |  0.5784 |     0.6764 |      44.0% |        0.0% |
| Hybrid RRF -> Rerank (Depth 15, FP32, len=192) |  0.5653 |     0.6587 |      41.6% |        0.0% |

## 5. CV Matching Evaluation Status

- **Status**: `not_evaluated`
- **Note**: Phase 2 CV matching evaluation has not been re-run against the full index; no synthetic or unvalidated numbers are reported.
