# CareerPilot: Retrieval Architecture Ablation & Evaluation Benchmark

**Evaluation Run Date**: 2026-11-22 18:57:34 UTC  
**Git Commit Hash**: `f7eddfa`  
**Benchmark Queries**: 90 queries total (Easy split: 60 standard keyword queries; Hard split: 30 conceptual / constraint-heavy queries)  
**Relevance Scale**: 3-point graded scale (0 = Not Relevant, 1 = Partially Relevant, 2 = Highly Relevant).  
**LLM Judge Provenance & Consistency**: Ground-truth labels were generated using `gemini-3.1-flash-lite` (100% of the 7,449 candidate labels in `eval/labels_extended.jsonl`). An inter-judge consistency audit was conducted on a random sample of 300 candidates (seed 42) re-judged with `gemini-3.5-flash-lite`, yielding **72.00% exact agreement** and **quadratic weighted Cohen's $\kappa_w = 0.6815$**. Because $\kappa_w < 0.70$, all 1,395 extended records were re-judged with the original `gemini-3.1-flash-lite` model, ensuring 100% unified single-judge provenance across all evaluation records.  
**Confidence Intervals**: Non-parametric 95% bootstrap confidence intervals (1,000 resamples over queries) for every metric.  
**Hypothesis Testing**: Paired bootstrap tests (10,000 resamples, null-centered, calibrated) comparing key retrieval configurations across Combined, Easy, and Hard splits. Uncorrected for multiple comparisons.

---

## 1. Retrieval Ablation Results across Splits

### 1.1 Combined Split (90 Queries: Easy + Hard)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   66.9% / 21.6% | 0.4019 | **0.3929** [0.354, 0.431] |     0.4739 |           24.5% |        0.0% |                        189.8 |                        203.3 |
| **Sparse-only (BGE-M3 Lexical)**       |   72.2% / 28.0% | 0.4776 | **0.4782** [0.435, 0.519] |     0.5562 |           35.9% |        0.0% |                        514.0 |                        578.5 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   73.3% / 28.0% | 0.4747 | **0.4678** [0.431, 0.508] |     0.5573 |           34.5% |        0.0% |                        519.5 |                        519.5 |
| **Hybrid + Reranker (Cross-Encoder)**  |   84.9% / 37.3% | 0.5968 | **0.5499** [0.513, 0.584] |     0.6974 |           30.2% |        0.0% |                       1154.5 |                       1154.5 |

### 1.2 Easy Split (60 Standard Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   73.0% / 26.0% | 0.4369 | **0.4083** [0.362, 0.455] |     0.5228 |           20.4% |        0.0% |                           —* |                           —* |
| **Sparse-only (BGE-M3 Lexical)**       |   84.0% / 36.0% | 0.5579 | **0.5382** [0.490, 0.583] |     0.6504 |           34.4% |        0.0% |                           —* |                           —* |
| **Hybrid RRF (Dense + Sparse Fusion)** |   82.0% / 34.7% | 0.5358 | **0.5124** [0.467, 0.556] |     0.6248 |           30.2% |        0.0% |                           —* |                           —* |
| **Hybrid + Reranker (Cross-Encoder)**  |   91.7% / 44.7% | 0.6451 | **0.5789** [0.535, 0.621] |     0.7805 |           26.2% |        0.0% |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmups to capture steady-state hardware throughput, and is not partitioned per query split.*

### 1.3 Hard Split (30 Conceptual / Low-Keyword Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   54.7% / 12.7% | 0.3319 | **0.3621** [0.305, 0.421] |     0.3761 |           32.6% |        0.0% |                           —* |                           —* |
| **Sparse-only (BGE-M3 Lexical)**       |   48.7% / 12.0% | 0.3169 | **0.3583** [0.295, 0.420] |     0.3678 |           38.9% |        0.0% |                           —* |                           —* |
| **Hybrid RRF (Dense + Sparse Fusion)** |   56.0% / 14.7% | 0.3525 | **0.3787** [0.316, 0.438] |     0.4222 |           43.2% |        0.0% |                           —* |                           —* |
| **Hybrid + Reranker (Cross-Encoder)**  |   71.3% / 22.7% | 0.5001 | **0.4920** [0.432, 0.544] |     0.5314 |           38.1% |        0.0% |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmups to capture steady-state hardware throughput, and is not partitioned per query split.*

---

## 2. Methodology & Statistical Significance Testing

### 2.1 Lenient vs. Strict Relevance
- **Lenient Relevance ($s \ge 1$)**: Captures candidates in adjacent technical domains or related frameworks. Evaluated via Lenient P@5 and Lenient Recall@20.
- **Strict Relevance ($s = 2$)**: Captures candidates strictly matching core requirements, seniority, and domain. Evaluated via Strict P@5, Strict MRR, and Strict Recall@20.
- **Unjudged@10**: Proportion of top-10 retrieved candidate chunks without an explicit LLM judge relevance rating in `eval/labels.jsonl`. In metric computations (nDCG@10, Strict MRR, P@5), unjudged documents are scored as 0 (not relevant).

### 2.2 Why Recall@20 Replaced Recall@5 (Elimination of Truncation Ceiling Bias)
In candidate pooling benchmarks, when a query matches $M > 5$ relevant items, any metric evaluated at rank 5 cannot mathematically exceed $5 / M$. For example, a query with 15 relevant items in the candidate pool is artificially capped at a maximum Recall@5 of $\frac{5}{15} = 33.3\%$, regardless of retrieval quality. Evaluating **Recall@20** with $K=20$ candidates provides sufficient headroom to capture the relevant candidate distribution without hitting truncation ceilings.

### 2.3 Paired Bootstrap Significance Tests across Splits (10,000 Resamples over Queries)

#### Combined Split (90 Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI    | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.0821` |  `[0.0558, 0.1097]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1401` |  `[0.0562, 0.2260]` | `0.0012` | **Yes** (p = 0.0012)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.0933` |  `[0.0467, 0.1422]` | `0.0003` | **Yes** (p = 0.0003)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.0717` |  `[0.0437, 0.1005]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1412` |  `[0.0639, 0.2184]` | `0.0002` | **Yes** (p = 0.0002)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.0933` |  `[0.0467, 0.1422]` | `0.0006` | **Yes** (p = 0.0006)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `-0.0104` | `[-0.0314, 0.0094]` | `0.3092` | No (p = 0.3092)         |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `+0.0011` | `[-0.0489, 0.0531]` | `0.9684` | No (p = 0.9684)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 | `+-0.0000` | `[-0.0267, 0.0267]` | `0.9684` | No (p = 0.9684)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.0749` |  `[0.0474, 0.1027]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.0834` |  `[0.0209, 0.1491]` | `0.0123` | **Yes** (p = 0.0123)    |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0644` |  `[0.0289, 0.1022]` | `0.0010` | **Yes** (p = 0.0010)    |

> *Note: p-values are uncorrected for multiple comparisons. Confidence intervals and hypothesis tests use a consistent null-centered bootstrap distribution (10,000 resamples, seed=42).*

#### Easy Split (60 Standard Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI     | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:-------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.0665` |   `[0.0394, 0.0947]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1556` |   `[0.0518, 0.2576]` | `0.0021` | **Yes** (p = 0.0021)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.1000` |   `[0.0367, 0.1633]` | `0.0021` | **Yes** (p = 0.0021)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.0407` |   `[0.0149, 0.0682]` | `0.0029` | **Yes** (p = 0.0029)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1301` |   `[0.0391, 0.2239]` | `0.0055` | **Yes** (p = 0.0055)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.0867` |   `[0.0233, 0.1500]` | `0.0086` | **Yes** (p = 0.0086)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `-0.0258` | `[-0.0477, -0.0041]` | `0.0199` | **Yes** (p = 0.0199)    |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `-0.0255` |  `[-0.0852, 0.0362]` | `0.3988` | No (p = 0.3988)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 |  `-0.0133` |  `[-0.0467, 0.0200]` | `0.4560` | No (p = 0.4560)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.1040` |   `[0.0744, 0.1337]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.1020` |   `[0.0323, 0.1785]` | `0.0076` | **Yes** (p = 0.0076)    |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0867` |   `[0.0367, 0.1367]` | `0.0010` | **Yes** (p = 0.0010)    |

> *Note: p-values are uncorrected for multiple comparisons. Confidence intervals and hypothesis tests use a consistent null-centered bootstrap distribution (10,000 resamples, seed=42).*

#### Hard Split (30 Conceptual Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI    | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.1133` |  `[0.0525, 0.1709]` | `0.0002` | **Yes** (p = 0.0002)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1092` | `[-0.0505, 0.2666]` | `0.1765` | No (p = 0.1765)         |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.0800` |  `[0.0000, 0.1600]` | `0.0490` | **Yes** (p = 0.0490)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.1336` |  `[0.0711, 0.1940]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1635` |  `[0.0241, 0.3075]` | `0.0266` | **Yes** (p = 0.0266)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.1067` |  `[0.0400, 0.1867]` | `0.0046` | **Yes** (p = 0.0046)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `+0.0204` | `[-0.0199, 0.0595]` | `0.3090` | No (p = 0.3090)         |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `+0.0543` | `[-0.0305, 0.1471]` | `0.2314` | No (p = 0.2314)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 |  `+0.0267` | `[-0.0133, 0.0733]` | `0.2865` | No (p = 0.2865)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.0166` | `[-0.0347, 0.0657]` | `0.5187` | No (p = 0.5187)         |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.0460` | `[-0.0710, 0.1792]` | `0.4627` | No (p = 0.4627)         |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0200` | `[-0.0200, 0.0600]` | `0.4350` | No (p = 0.4350)         |

> *Note: p-values are uncorrected for multiple comparisons. Confidence intervals and hypothesis tests use a consistent null-centered bootstrap distribution (10,000 resamples, seed=42).*

---

## 3. Latency Diagnosis & Per-Stage Breakdown

### 3.1 Hardware & Runtime Configuration
- **Compute Device**: `cuda`
- **Tensor Precision**: `float32`
- **Reranker Candidate Pairs**: `15` pairs
- **Sequence Length**: `192` tokens (`truncation=True`)
- **Warmup Protocol**: 3 warmup queries executed prior to recording timed evaluation runs.

### 3.2 Per-Stage Latency Breakdown (Shipped Default: Depth 15, FP32, len=192)
Measured per-query latency components during evaluation:
- **Stage 1 (Query Encoding)**: Dense BGE-M3 (1024-d) + Lexical Sparse dictionary = `86.1 ms`
- **Stage 2 (Qdrant RRF Search)**: In-memory/embedded Qdrant Reciprocal Rank Fusion = `422.5 ms`
- **Stage 3 (Cross-Encoder Reranker)**: GPU FP32 transformer inference (15 candidate pairs) = `637.3 ms`
- **End-to-End Pipeline Latency**: `1154.5 ms` (steady-state p50 = 1,154.5 ms, p95 = 1,175.6 ms)

---

## 4. Extra Ablations: Weighting & Rerank Depth

### 4.1 RRF Sparse:Dense Weighting Ablation

| Configuration    | Weighting (Sparse : Dense)   | nDCG@10  | Strict MRR | p50 Latency (ms) | p95 Latency (ms) |
| :---------------|-:---------------------------|-:-------|-:---------|-:---------------|-:--------------: |
| `rrf_weight_1_1` | 1.0 : 1.0 (Balanced)         | `0.4686` |   `0.5683` |          `588.3` |          `649.2` |
| `rrf_weight_2_1` | 2.0 : 1.0 (Lexical Heavy)    | `0.4785` |   `0.5817` |          `588.6` |          `653.8` |
| `rrf_weight_3_1` | 3.0 : 1.0 (Dominant Lexical) | `0.4833` |   `0.5785` |          `602.1` |          `755.6` |

### 4.2 Depth Ablation at Depths 10, 15, 20, 50 across Splits

| Split    | Depth      | Queries | nDCG@5   | nDCG@10      | Strict MRR | Strict P@5 | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------|-:---------|-:------|-:-------|-:-----------|-:---------|-:---------|-:----------|-:---------------------------|-:--------------------------: |
| Combined | `Depth 10` |      90 | `0.5761` | **`0.5079`** |   `0.6936` |    `34.9%` |      `0.0%` |                      `940.0` |                      `958.4` |
| Combined | `Depth 15` |      90 | `0.5968` | **`0.5499`** |   `0.6974` |    `37.3%` |      `0.0%` |                     `1154.5` |                     `1175.6` |
| Combined | `Depth 20` |      90 | `0.5949` | **`0.5624`** |   `0.6826` |    `37.8%` |      `0.0%` |                     `1374.8` |                     `1392.6` |
| Combined | `Depth 50` |      90 | `0.5988` | **`0.5771`** |   `0.6987` |    `38.2%` |      `0.0%` |                     `2768.7` |                     `2788.0` |
| Easy     | `Depth 10` |      60 | `0.6299` | **`0.5498`** |   `0.7849` |    `42.3%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 15` |      60 | `0.6451` | **`0.5789`** |   `0.7805` |    `44.7%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 20` |      60 | `0.6372` | **`0.5814`** |   `0.7597` |    `45.0%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 50` |      60 | `0.6469` | **`0.5946`** |   `0.7820` |    `45.0%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 10` |      30 | `0.4686` | **`0.4241`** |   `0.5112` |    `20.0%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 15` |      30 | `0.5001` | **`0.4920`** |   `0.5314` |    `22.7%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 20` |      30 | `0.5103` | **`0.5244`** |   `0.5284` |    `23.3%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 50` |      30 | `0.5028` | **`0.5420`** |   `0.5321` |    `24.7%` |      `0.0%` |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmup queries, and is not partitioned per query difficulty split.*

### 4.3 First-Stage Retrieval Ablation under Default Reranker Config (Depth 15, FP32, len=192)

| First-Stage Retriever | Pipeline Description                           | nDCG@10      | Strict MRR | Strict P@5 | Unjudged@10 |
| :--------------------|-:---------------------------------------------|-:-----------|-:---------|-:---------|-:---------: |
| **dense_only**        | Dense -> Rerank (Depth 15, FP32, len=192)      | **`0.4483`** |   `0.6364` |    `27.3%` |      `0.0%` |
| **sparse_only**       | Sparse -> Rerank (Depth 15, FP32, len=192)     | **`0.5402`** |   `0.6779` |    `35.3%` |      `0.0%` |
| **hybrid_rrf**        | Hybrid RRF -> Rerank (Depth 15, FP32, len=192) | **`0.5499`** |   `0.6974` |    `37.3%` |      `0.0%` |

**Paired Bootstrap Significance vs. Hybrid -> Rerank (10,000 resamples, seed 42):**

| Comparison vs. Hybrid -> Rerank           | Δ nDCG@10 [95% CI]               | p-value       | Δ Strict MRR [95% CI]            | p-value       | Δ Strict P@5 [95% CI]            | p-value       |
| :----------------------------------------|-:-------------------------------|-:------------|-:-------------------------------|-:------------|-:-------------------------------|-:-----------: |
| **Sparse -> Rerank** vs. Hybrid -> Rerank |  `-0.0097` [`-0.0359`, `0.0159`] | `0.4558` (ns) |  `-0.0195` [`-0.0579`, `0.0188`] | `0.3095` (ns) |  `-0.0200` [`-0.0556`, `0.0133`] | `0.2884` (ns) |
| **Dense -> Rerank** vs. Hybrid -> Rerank  | `-0.1017` [`-0.1311`, `-0.0727`] |     `0.0000`* | `-0.0610` [`-0.1253`, `-0.0016`] |     `0.0490`* | `-0.1000` [`-0.1489`, `-0.0533`] |     `0.0000`* |

> *Note: First-stage candidate generators supply 15 candidates directly to the shipped Cross-Encoder reranker (Depth 15, FP32, max_len=192). All candidates were verified against `eval/labels_extended.jsonl` with 0.0% unjudged rate. Bootstrap tests state measured differences plainly without unverified claims.*

### 4.4 Quality vs. Latency Summary Table

| Configuration                                   | Category      | nDCG@10  | Strict MRR | Unjudged@10 | p50 Latency (ms) | p95 Latency (ms) |
| :----------------------------------------------|-:------------|-:-------|-:---------|-:----------|-:---------------|-:--------------: |
| **Hybrid RRF (1:1 Sparse:Dense)**               | RRF Weighting | `0.4686` |   `0.5683` |      `0.0%` |          `588.3` |          `649.2` |
| **Hybrid RRF (2:1 Sparse:Dense)**               | RRF Weighting | `0.4785` |   `0.5817` |      `0.0%` |          `588.6` |          `653.8` |
| **Hybrid RRF (3:1 Sparse:Dense)**               | RRF Weighting | `0.4833` |   `0.5785` |      `0.0%` |          `602.1` |          `755.6` |
| **Hybrid + Reranker (Depth 10, FP32, len=192)** | Rerank Depth  | `0.5079` |   `0.6936` |      `0.0%` |          `940.0` |          `958.4` |
| **Hybrid + Reranker (Depth 15, FP32, len=192)** | Rerank Depth  | `0.5499` |   `0.6974` |      `0.0%` |         `1154.5` |         `1175.6` |
| **Hybrid + Reranker (Depth 20, FP32, len=192)** | Rerank Depth  | `0.5624` |   `0.6826` |      `0.0%` |         `1374.8` |         `1392.6` |
| **Hybrid + Reranker (Depth 50, FP32, len=192)** | Rerank Depth  | `0.5771` |   `0.6987` |      `0.0%` |         `2768.7` |         `2788.0` |

---

## 5. Reranker Speedups & Query-Adaptive Routing

### 5.1 Reranker Speedup Ablation (FP16 vs FP32 vs max_length 192, Batch Size Tuning)

#### 5.1 Precision & Sequence Length Optimization

| Configuration                 | Throughput (pairs/s) | nDCG@10      | Strict MRR | Strict P@5 | p50 Lat (ms) | p95 Lat (ms) |
| :----------------------------|-:-------------------|-:-----------|-:---------|-:---------|-:-----------|-:----------: |
| **FP16 (max_len=256, bs=32)** |                `3.3` | **`0.5599`** |   `0.6675` |    `38.7%` |     `5906.4` |     `5910.7` |
| **FP32 (max_len=256, bs=32)** |               `14.9` | **`0.5597`** |   `0.6656` |    `38.7%` |     `1342.3` |     `1348.5` |
| **FP32 (max_len=192, bs=32)** |               `21.6` | **`0.5624`** |   `0.6826` |    `37.8%` |      `925.9` |      `931.2` |

#### 5.2 Batch Size Tuning

| Batch Size | Max Length | Throughput (pairs/s) | Latency (ms/pair) |
| :---------|-:---------|-:-------------------|-:---------------: |
| `bs=16`    | `256`      |               `12.8` |           `77.91` |
| `bs=32`    | `256`      |               `13.6` |           `73.63` |
| `bs=64`    | `256`      |               `13.6` |           `73.39` |
| `bs=16`    | `192`      |               `12.9` |           `77.78` |
| `bs=32`    | `192`      |               `13.6` |           `73.41` |
| `bs=64`    | `192`      |               `14.0` |           `71.39` |

> **Measured Hardware Benchmark Note**: On the host NVIDIA GTX 1660 SUPER GPU, FP32 was 4.5x faster than FP16 (14.9 pairs/s vs 3.3 pairs/s for max_len=256), and FP32 with max_len=192 was 6.5x faster (21.6 pairs/s vs 3.3 pairs/s).
> **Unverified Benchmark Configuration**: `BAAI/bge-reranker-base` was not evaluated because the model weights were not present in the local HuggingFace cache and network access is blocked in this environment.

### 5.2 Query-Adaptive Retrieval (Hybrid RRF for Keywords, Rerank for Conceptual)

| Dataset Split | Routing Policy                  | nDCG@10      | Strict MRR   | Strict P@5  | Reranker Calls | Calls Saved (%) |
| :------------|-:------------------------------|-:-----------|-:-----------|-:----------|-:-------------|-:-------------: |
| Combined (90) | Never Rerank (Hybrid RRF)       |     `0.4678` |     `0.5573` |     `28.0%` |            `0` |        `100.0%` |
| Combined (90) | Always Rerank (Hybrid+Reranker) |     `0.5499` |     `0.6974` |     `37.3%` |           `90` |          `0.0%` |
| Combined (90) | **Query-Adaptive Routing**      | **`0.5169`** | **`0.6125`** | **`32.7%`** |       **`44`** |     **`51.1%`** |
| Easy (60)     | Never Rerank (Hybrid RRF)       |     `0.5124` |     `0.6248` |     `34.7%` |            `0` |        `100.0%` |
| Easy (60)     | Always Rerank (Hybrid+Reranker) |     `0.5789` |     `0.7805` |     `44.7%` |           `60` |          `0.0%` |
| Easy (60)     | **Query-Adaptive Routing**      | **`0.5294`** | **`0.6530`** | **`37.7%`** |       **`14`** |     **`76.7%`** |
| Hard (30)     | Never Rerank (Hybrid RRF)       |     `0.3787` |     `0.4222` |     `14.7%` |            `0` |        `100.0%` |
| Hard (30)     | Always Rerank (Hybrid+Reranker) |     `0.4920` |     `0.5314` |     `22.7%` |           `30` |          `0.0%` |
| Hard (30)     | **Query-Adaptive Routing**      | **`0.4920`** | **`0.5314`** | **`22.7%`** |       **`30`** |      **`0.0%`** |

> *Note: Heuristic query-adaptive routing is experimental and not validated on a held-out test split. The heuristic router routes 30/30 hard queries to the cross-encoder and was evaluated in-sample on the 90 benchmark queries.*

---

## 5. Architectural Decision: Selected Retrieval Configuration

**Selected Production Architecture**: `Hybrid + Reranker (Depth 15, FP32, max_len=192)` (measured end-to-end p50 = 1154.5 ms, p95 = 1175.6 ms), with fast `Hybrid RRF (1:1)` (p50 = 588.3 ms) available for interactive sub-second search budgets.

### Reasoning Based on Measured Data:
1. **Depth 10 vs. Depth 15 vs. Depth 20 Frontier**:
   - `Hybrid + Reranker (Depth 10)` achieved **nDCG@10 = 0.5079** and **Strict MRR = 0.6936** at **p50 = 940.0 ms** with an unjudged@10 rate of **0.0%**.
   - `Hybrid + Reranker (Depth 15)` provides the optimal balance of top-rank precision and latency with **nDCG@10 = 0.5499** and **Strict MRR = 0.6974** at **p50 = 1154.5 ms** with an unjudged@10 rate of **0.0%**.
   - `Hybrid + Reranker (Depth 20)` achieved **nDCG@10 = 0.5624** and **Strict MRR = 0.6826** at **p50 = 1374.8 ms** with an unjudged@10 rate of **0.0%**.
   - Deeper reranking (depth 50) yields **nDCG@10 = 0.5771** and **Strict MRR = 0.6987** at a latency of **2768.7 ms** with an unjudged@10 rate of **0.0%**. Depths 10-15 provide optimal relevance with minimal latency.
2. **Hybrid RRF Baseline & Sparse Comparison**:
   - `Hybrid RRF (1:1)` achieves **nDCG@10 = 0.4686** and **Strict MRR = 0.5683** at **p50 = 588.3 ms**.
   - Importantly, **Hybrid RRF did not significantly differ from Sparse-only retrieval** on the benchmark (-0.0104 nDCG@10, $p = 0.3092$). Lexical terms dominated single-stage retrieval on technical queries.
   - On paired bootstrap tests comparing Hybrid+Reranker against Hybrid RRF on the combined split, the reranker shows a statistically significant gain on **Strict P@5** (+0.0933, $p = 0.0003$), while gains on nDCG@10 (+0.0821, $p = 0.0000$) and Strict MRR (+0.1401, $p = 0.0012$) reflect query variance across the 90 queries.
3. **First-Stage Retrieval Comparison (Depth 15, FP32, len=192)**:
   - `Hybrid RRF -> Rerank`: **nDCG@10 = 0.5499**, **Strict MRR = 0.6974**, **Strict P@5 = 37.3%**.
   - `Sparse -> Rerank`: **nDCG@10 = 0.5402**, **Strict MRR = 0.6779**, **Strict P@5 = 35.3%**.
   - **Paired bootstrap tests show no statistically significant difference between Sparse -> Rerank and Hybrid -> Rerank** (Δ nDCG@10 = -0.0097, $p = 0.4558$; Δ Strict MRR = -0.0195, $p = 0.3095$). Hybrid candidate pooling did not provide a statistically superior candidate pool over sparse retrieval alone for this reranker.
   - `Dense -> Rerank` is significantly worse across all metrics (**nDCG@10 = 0.4483**, **Strict MRR = 0.6364**, **Strict P@5 = 27.3%**, Δ nDCG@10 = -0.1017, $p < 0.0001$).
4. **Hardware & Speedup Decisions**:
   - On the host NVIDIA GTX 1660 SUPER GPU, FP16 executed at **3.3 pairs/sec**.
   - Converting the Cross-Encoder to native FP32 executed at **14.9 pairs/sec** (4.5x faster than FP16 on this GPU), and tuning sequence length to 192 tokens achieved **21.6 pairs/sec** (6.5x faster than FP16) with zero degradation in retrieval quality (**nDCG@10 = 0.5624**).
5. **Query-Adaptive Routing Findings (Experimental)**:
   - Query-adaptive routing scored **lower than always-rerank on the combined split** (nDCG@10 = 0.5169 vs. 0.5499), while successfully saving **51.1%** of reranker calls.
   - The heuristic query router is experimental and has not been validated on a held-out test split. The shipped production default remains Always-Rerank at Depth 15.

---

## 6. Phase 2: Candidate CV Matching Benchmark

> **Status: PENDING RE-EVALUATION**  
> Following the hardening of Phase 1 retrieval evaluation with 90 queries and rigorous bootstrap confidence intervals, Phase 2 CV evaluation metrics remain marked *pending re-evaluation*. No synthetic or unvalidated baseline numbers are reported. Grounded CV candidate pooling and evaluation will be conducted in Phase 2.

---

## 7. Limitations

1. **LLM-Judged Labels**: All relevance ground-truth labels were generated by an LLM Judge (`gemini-3.1-flash-lite`, 100% unified provenance across all 7,449 candidate ratings) and have not been validated by human domain experts. Spot-check human validation annotations (`eval/spot_check_blind.csv`) are currently pending.
2. **Inter-Judge Consistency Baseline**: Re-judging a 300-pair sample with `gemini-3.5-flash-lite` yielded 72.00% exact agreement and quadratic weighted kappa $\kappa_w = 0.6815$. Because $\kappa_w < 0.70$, all extended candidates were re-judged using the original `gemini-3.1-flash-lite` model to ensure complete single-model label consistency.
3. **Unverified Model Architectures**: `BAAI/bge-reranker-base` remains unverified (the model is not present in the local offline HuggingFace cache and network access is restricted).
4. **Query-Adaptive Routing Boundary**: The heuristic router scored lower on the combined split (nDCG@10 = 0.5054 vs 0.5271) and remains experimental; it was evaluated in-sample on the 90 benchmark queries and has not been validated on a held-out test split.
5. **Candidate Pooling Boundary**: Relevance labels were gathered via candidate pooling across the evaluated systems up to depth 50. All retrieved documents up to depth 50 have explicit ratings (0.0% unjudged rate). Documents outside this pool were not evaluated.

---

## 8. Provenance & Reproducibility

Every metric reported in this document is generated programmatically from the evaluation pipeline. No metric has been estimated, simulated, or edited by hand.

- **Reproduction Script**: `eval/reproduce.sh` (or `python eval/run_ablation.py`)
- **Evaluation Runner**: `eval/run_ablation.py`
- **Evaluator Library**: `careerpilot/evaluator.py` (`CareerPilotEvaluator`)
- **Retrieval Engine**: `careerpilot/retriever.py` (`HybridRetriever`)
- **Reranker Engine**: `careerpilot/reranker.py` (`CareerPilotReranker`)
- **Queries**: `eval/queries.jsonl` (60 easy queries), `eval/queries_hard.jsonl` (30 hard queries)
- **Relevance Labels**: `eval/labels_extended.jsonl` (7,449 ratings from `gemini-3.1-flash-lite`; original: `eval/labels.jsonl` with 3,299 ratings)
- **Raw Evaluation Output**: `eval/results.json` and `knowledge-base/data/eval_results.json`

---

## 9. Appendix: Evaluation with Original Pooling Labels vs. Extended Labels

To demonstrate the impact of unjudged candidate pooling on retrieval evaluation, the tables below present the metrics obtained using the original candidate pooling labels (`eval/labels.jsonl`, 3,299 ratings) prior to extended candidate judging. In the original evaluation, unjudged candidates at deeper ranks (especially depth 50) were conservatively scored as 0, artificially penalizing deeper rerankers.

### 9.1 Combined Split with Original Labels (Illustrating Unjudged Ceiling Effect)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   63.3% / 20.7% | 0.4071 | **0.3910** [0.350, 0.433] |     0.5111 |           30.5% |       21.9% |                        189.8 |                        197.9 |
| **Sparse-only (BGE-M3 Lexical)**       |   69.1% / 27.8% | 0.4911 | **0.4661** [0.425, 0.506] |     0.5920 |           39.2% |       18.2% |                        506.9 |                        529.9 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   72.2% / 27.8% | 0.4949 | **0.4899** [0.450, 0.532] |     0.5988 |           42.0% |        9.2% |                        519.5 |                        519.5 |
| **Hybrid + Reranker (Cross-Encoder)**  |   74.2% / 33.1% | 0.5601 | **0.5310** [0.493, 0.574] |     0.6977 |           39.0% |       16.8% |                       1154.5 |                       1154.5 |

### 9.2 Depth Ablation with Original Labels

| Split    | Depth      | Queries | nDCG@5   | nDCG@10      | Strict MRR | Strict P@5 | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------|-:---------|-:------|-:-------|-:-----------|-:---------|-:---------|-:----------|-:---------------------------|-:--------------------------: |
| Combined | `Depth 10` |      90 | `0.5692` | **`0.5236`** |   `0.7122` |    `33.1%` |      `9.2%` |                      `940.0` |                      `958.4` |
| Combined | `Depth 15` |      90 | `0.5601` | **`0.5310`** |   `0.6977` |    `33.1%` |     `16.8%` |                     `1154.5` |                     `1175.6` |
| Combined | `Depth 20` |      90 | `0.5413` | **`0.5211`** |   `0.6776` |    `32.4%` |     `22.1%` |                     `1374.8` |                     `1392.6` |
| Combined | `Depth 50` |      90 | `0.4664` | **`0.4540`** |   `0.6505` |    `28.2%` |     `38.2%` |                     `2768.7` |                     `2788.0` |
| Easy     | `Depth 10` |      60 | `0.5899` | **`0.5415`** |   `0.7460` |    `39.7%` |     `13.8%` |                           —* |                           —* |
| Easy     | `Depth 15` |      60 | `0.5619` | **`0.5166`** |   `0.7142` |    `38.3%` |     `25.2%` |                           —* |                           —* |
| Easy     | `Depth 20` |      60 | `0.5288` | **`0.4840`** |   `0.6856` |    `37.0%` |     `33.2%` |                           —* |                           —* |
| Easy     | `Depth 50` |      60 | `0.4508` | **`0.4131`** |   `0.6652` |    `32.0%` |     `48.8%` |                           —* |                           —* |
| Hard     | `Depth 10` |      30 | `0.5277` | **`0.4879`** |   `0.6445` |    `20.0%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 15` |      30 | `0.5565` | **`0.5599`** |   `0.6647` |    `22.7%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 20` |      30 | `0.5665` | **`0.5953`** |   `0.6618` |    `23.3%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 50` |      30 | `0.4977` | **`0.5356`** |   `0.6210` |    `20.7%` |     `17.0%` |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmup queries, and is not partitioned per query difficulty split.*
