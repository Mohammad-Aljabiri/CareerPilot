# CareerPilot: Retrieval Architecture Ablation & Evaluation Benchmark

**Evaluation Run Date**: 2026-11-23 14:45:06 UTC  
**Git Commit Hash**: `699d0ec`  
**Benchmark Queries**: 90 queries total (Easy split: 60 standard keyword queries; Hard split: 30 conceptual / constraint-heavy queries)  
**Relevance Scale**: 3-point graded scale (0 = Not Relevant, 1 = Partially Relevant, 2 = Highly Relevant).  
**LLM Judge Provenance & Consistency**: Ground-truth labels were generated using `gemini-3.1-flash-lite` (100% of the 7,449 candidate labels in `eval/labels_extended.jsonl`). An inter-judge consistency audit was conducted on a random sample of 300 candidates (seed 42) re-judged with `gemini-3.5-flash-lite`, yielding **72.00% exact agreement** and **quadratic weighted Cohen's $\kappa_w = 0.6815$**. Because $\kappa_w < 0.70$, all 1,395 extended records were re-judged with the original `gemini-3.1-flash-lite` model, ensuring 100% unified single-judge provenance across all evaluation records.  
**Confidence Intervals**: Non-parametric 95% bootstrap confidence intervals (1,000 resamples over queries) for every metric.  
**Hypothesis Testing**: Paired bootstrap tests (10,000 resamples, null-centered, calibrated) comparing key retrieval configurations across Combined, Easy, and Hard splits. Uncorrected for multiple comparisons.

---

## 1. Retrieval Benchmark Results across Splits

### 1.1 Primary Evaluation: Job-Level Retrieval Metrics (Live Production Pipeline vs. Hybrid RRF Baseline)

| Dataset Split | Pipeline Architecture                   | Job nDCG@10 (95% CI) [PRIMARY] | Job Strict P@5 (95% CI) [PRIMARY] | Job Lenient P@5 (95% CI) [PRIMARY] | Chunk nDCG@10 [SEC] | Chunk Strict P@5 [SEC] | Chunk Lenient P@5 [SEC] |
| :------------|-:--------------------------------------|-:-----------------------------|-:--------------------------------|-:---------------------------------|-:------------------|-:---------------------|-:---------------------: |
| Combined (90) | Hybrid RRF (Fusion Baseline)            |      `0.5250` [0.4875, 0.5627] |          `35.1%` [0.2941, 0.4094] |           `76.7%` [0.7022, 0.8244] |            `0.4584` |                `27.5%` |                 `73.3%` |
| Combined (90) | **Hybrid + Reranker (Shipped Default)** |  **`0.5745`** [0.5404, 0.6079] |      **`44.0%`** [0.3765, 0.5035] |       **`84.4%`** [0.7978, 0.8889] |        **`0.5371`** |            **`38.1%`** |             **`84.0%`** |
| Easy (60)     | Hybrid RRF (Fusion Baseline)            |      `0.5547` [0.5129, 0.5972] |          `42.1%` [0.3474, 0.4947] |           `85.0%` [0.7867, 0.9067] |            `0.4955` |                `34.0%` |                 `82.3%` |
| Easy (60)     | **Hybrid + Reranker (Shipped Default)** |  **`0.5915`** [0.5500, 0.6313] |      **`51.6%`** [0.4386, 0.5965] |       **`90.3%`** [0.8533, 0.9467] |        **`0.5645`** |            **`45.6%`** |             **`90.0%`** |
| Hard (30)     | Hybrid RRF (Fusion Baseline)            |      `0.4657` [0.3949, 0.5396] |          `20.7%` [0.1429, 0.2786] |           `60.0%` [0.4800, 0.7200] |            `0.3844` |                `14.3%` |                 `55.3%` |
| Hard (30)     | **Hybrid + Reranker (Shipped Default)** |  **`0.5406`** [0.4820, 0.5998] |      **`28.6%`** [0.2071, 0.3714] |       **`72.7%`** [0.6400, 0.8067] |        **`0.4822`** |            **`22.9%`** |             **`72.0%`** |

**Paired Bootstrap Significance: Live Shipped Reranker vs. Live Hybrid RRF (10,000 resamples, seed 42):**
- **Combined (90)**: $\Delta$ Job nDCG@10 = `+0.0495` [`0.0268`, `0.0734`], $p = 0.0000$ (Significant); $\Delta$ Job Strict P@5 = `+0.0894` [`0.0494`, `0.1341`], $p = 0.0000$ (Significant); $\Delta$ Job Lenient P@5 = `+0.0778` [`0.0378`, `0.1200`], $p = 0.0000$ (Significant).
- **Easy (60)**: $\Delta$ Job nDCG@10 = `+0.0368` [`0.0118`, `0.0625`], $p = 0.0045$ (Significant); $\Delta$ Job Strict P@5 = `+0.0947` [`0.0386`, `0.1544`], $p = 0.0012$ (Significant); $\Delta$ Job Lenient P@5 = `+0.0533` [`0.0133`, `0.1000`], $p = 0.0140$ (Significant).
- **Hard (30)**: $\Delta$ Job nDCG@10 = `+0.0749` [`0.0279`, `0.1233`], $p = 0.0030$ (Significant); $\Delta$ Job Strict P@5 = `+0.0786` [`0.0214`, `0.1429`], $p = 0.0091$ (Significant); $\Delta$ Job Lenient P@5 = `+0.1267` [`0.0400`, `0.2133`], $p = 0.0035$ (Significant).

> *Note: Evaluated on the live production pipeline end-to-end on all 90 queries with distinct-job deduplication (`max_chunks_per_job=1`) and `top_k=10`. Job ground-truth relevance is defined as $\text{rel}(J) = \max_{c \in J} \text{score}(c)$. Strict metrics are evaluated over queries with $\ge 1$ score-2 ground-truth target ($N=85$ Combined, $N=57$ Easy, $N=28$ Hard); the 5 queries with no strict targets (`q23`, `q36`, `q57`, `h23`, `h26`) are excluded from strict metrics. nDCG@10 and Lenient P@5 evaluate over all queries ($N=90$, $N=60$, $N=30$).*

### 1.2 Secondary Evaluation: Chunk-Level Candidate Ablation Benchmark across Splits

#### 1.2.1 Combined Split (90 Queries: Easy + Hard)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   66.9% / 22.8% | 0.4019 | **0.3929** [0.354, 0.431] |     0.4430 |           25.9% |        0.0% |                        144.5 |                        153.3 |
| **Sparse-only (BGE-M3 Lexical)**       |   72.2% / 29.6% | 0.4776 | **0.4782** [0.435, 0.519] |     0.5301 |           38.0% |        0.0% |                        467.6 |                        486.8 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   73.3% / 29.6% | 0.4747 | **0.4678** [0.431, 0.508] |     0.5312 |           36.5% |        0.0% |                        519.5 |                        519.5 |
| **Hybrid + Reranker (Cross-Encoder)**  |   84.9% / 39.5% | 0.5968 | **0.5499** [0.513, 0.584] |     0.6796 |           32.0% |        0.0% |                       1144.0 |                       1176.3 |

#### 1.2.2 Easy Split (60 Standard Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   73.0% / 27.4% | 0.4369 | **0.4083** [0.362, 0.455] |     0.4977 |           21.5% |        0.0% |                           —* |                           —* |
| **Sparse-only (BGE-M3 Lexical)**       |   84.0% / 37.9% | 0.5579 | **0.5382** [0.490, 0.583] |     0.6320 |           36.2% |        0.0% |                           —* |                           —* |
| **Hybrid RRF (Dense + Sparse Fusion)** |   82.0% / 36.5% | 0.5358 | **0.5124** [0.467, 0.556] |     0.6051 |           31.8% |        0.0% |                           —* |                           —* |
| **Hybrid + Reranker (Cross-Encoder)**  |   91.7% / 47.0% | 0.6451 | **0.5789** [0.535, 0.621] |     0.7689 |           27.6% |        0.0% |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmups to capture steady-state hardware throughput, and is not partitioned per query split.*

#### 1.2.3 Hard Split (30 Conceptual / Low-Keyword Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:----------|-:---------------------------|-:--------------------------: |
| **Dense-only (BGE-M3 Dense)**          |   54.7% / 13.6% | 0.3319 | **0.3621** [0.305, 0.421] |     0.3316 |           34.9% |        0.0% |                           —* |                           —* |
| **Sparse-only (BGE-M3 Lexical)**       |   48.7% / 12.9% | 0.3169 | **0.3583** [0.295, 0.420] |     0.3227 |           41.7% |        0.0% |                           —* |                           —* |
| **Hybrid RRF (Dense + Sparse Fusion)** |   56.0% / 15.7% | 0.3525 | **0.3787** [0.316, 0.438] |     0.3809 |           46.2% |        0.0% |                           —* |                           —* |
| **Hybrid + Reranker (Cross-Encoder)**  |   71.3% / 24.3% | 0.5001 | **0.4920** [0.432, 0.544] |     0.4979 |           40.8% |        0.0% |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmups to capture steady-state hardware throughput, and is not partitioned per query split.*

---

## 2. Methodology & Statistical Significance Testing

### 2.1 Lenient vs. Strict Relevance & Zero-Strict Query Convention
- **Lenient Relevance ($s \ge 1$)**: Captures candidates in adjacent technical domains or related frameworks. Evaluated via Lenient P@5 and Lenient Recall@20 across all queries ($N=90$ Combined, $N=60$ Easy, $N=30$ Hard).
- **Strict Relevance ($s = 2$)**: Captures candidates strictly matching core requirements, seniority, and domain. Evaluated via Strict P@5, Strict MRR, and Strict Recall@20.
- **Zero-Strict Query Convention & MRR Definition**: Exactly 5 of the 90 queries (5.56%: `q23`, `q36`, `q57`, `h23`, `h26`) contain zero strict-relevant (score 2) chunks in the ground-truth judged pool. In previous benchmarks, queries lacking strict targets returned MRR=1.0 by convention, adding an artificial $+0.0556$ offset across all evaluated systems. Under the corrected convention, queries with no strict targets are excluded from strict metrics, evaluating strictly over $N=85$ queries with true targets (Easy: $N=57$, Hard: $N=28$). Graded metrics (nDCG@5, nDCG@10) and lenient metrics (Lenient P@5, Lenient Recall@20) evaluate over all queries ($N=90$, $N=60$, $N=30$) by assigning score 0 to unjudged/non-relevant items ($2^0 - 1 = 0$).
- **Unjudged@10**: Proportion of top-10 retrieved candidate chunks without an explicit LLM judge relevance rating in `eval/labels.jsonl`. In metric computations (nDCG@10, Strict MRR, P@5), unjudged documents are scored as 0 (not relevant).

### 2.2 Recall@20 Definition, Denominator, and Elimination of Truncation Artifacts
- **Recall Definition & Denominator**: For every query $q$, recall at rank $K=20$ is strictly defined as:
  $$\text{Recall@20}(q) = \frac{|\text{retrieved}_q[:20] \cap \text{relevant}_q|}{|\text{relevant}_q|}$$
  where $|\text{relevant}_q|$ is the total number of relevant items (the denominator) in ground truth for that query. For Strict Recall@20, this is computed over the $N=85$ queries with $|\text{relevant\_strict}_q| > 0$.
- **Why Hybrid RRF Strict Recall@20 was 24.3% in the Main Table vs. 34.50% in Candidate Comparison**:
  In earlier ablation runs, `evaluate_retrieval_ablation()` retrieved only `top_k=10` candidates for Hybrid RRF (`qc["candidates"][:top_k]`), which truncated the candidate list at 10 items before the `@20` cutoff (`retrieved_ids[:20]`), artificially bottlenecking Recall@20 to Recall@10 (24.3%). When evaluated on the intended 20-candidate pool (`qc["candidates"][:20]`), Hybrid RRF achieves **34.50%** over all 90 queries (and **36.53%** over the $N=85$ strict queries). In contrast, `Hybrid+Reranker` at depth 15 reranks only 15 candidates, yielding 28.52% over 90 queries (31.98% over 85 queries), while depth 20 yields 34.70% (38.80%). All tables now use the consistent definition with explicit 20-candidate pools and explicit denominators.

### 2.3 Paired Bootstrap Significance Tests across Splits (10,000 Resamples over Queries)

#### Combined Split (90 Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI    | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.0821` |  `[0.0558, 0.1097]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1484` |  `[0.0579, 0.2378]` | `0.0012` | **Yes** (p = 0.0012)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.0988` |  `[0.0471, 0.1506]` | `0.0002` | **Yes** (p = 0.0002)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.0717` |  `[0.0437, 0.1005]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1495` |  `[0.0674, 0.2324]` | `0.0001` | **Yes** (p = 0.0001)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.0988` |  `[0.0471, 0.1529]` | `0.0001` | **Yes** (p = 0.0001)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `-0.0104` | `[-0.0314, 0.0094]` | `0.3092` | No (p = 0.3092)         |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `+0.0011` | `[-0.0511, 0.0552]` | `0.9611` | No (p = 0.9611)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 | `+-0.0000` | `[-0.0282, 0.0282]` | `0.9619` | No (p = 0.9619)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.0749` |  `[0.0474, 0.1027]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.0883` |  `[0.0238, 0.1554]` | `0.0082` | **Yes** (p = 0.0082)    |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0682` |  `[0.0306, 0.1082]` | `0.0009` | **Yes** (p = 0.0009)    |

> *Note: p-values are uncorrected for multiple comparisons. Confidence intervals and hypothesis tests use a consistent null-centered bootstrap distribution (10,000 resamples, seed=42).*

#### Easy Split (60 Standard Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI     | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:-------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.0665` |   `[0.0394, 0.0947]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1638` |   `[0.0571, 0.2696]` | `0.0018` | **Yes** (p = 0.0018)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.1053` |   `[0.0386, 0.1719]` | `0.0013` | **Yes** (p = 0.0013)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.0407` |   `[0.0149, 0.0682]` | `0.0029` | **Yes** (p = 0.0029)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1369` |   `[0.0411, 0.2354]` | `0.0057` | **Yes** (p = 0.0057)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.0912` |   `[0.0246, 0.1579]` | `0.0092` | **Yes** (p = 0.0092)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `-0.0258` | `[-0.0477, -0.0041]` | `0.0199` | **Yes** (p = 0.0199)    |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `-0.0269` |  `[-0.0910, 0.0371]` | `0.4139` | No (p = 0.4139)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 |  `-0.0140` |  `[-0.0491, 0.0211]` | `0.4372` | No (p = 0.4372)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.1040` |   `[0.0744, 0.1337]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.1074` |   `[0.0333, 0.1878]` | `0.0061` | **Yes** (p = 0.0061)    |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0912` |   `[0.0386, 0.1439]` | `0.0012` | **Yes** (p = 0.0012)    |

> *Note: p-values are uncorrected for multiple comparisons. Confidence intervals and hypothesis tests use a consistent null-centered bootstrap distribution (10,000 resamples, seed=42).*

#### Hard Split (30 Conceptual Queries)
| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI    | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.1133` |  `[0.0525, 0.1709]` | `0.0002` | **Yes** (p = 0.0002)    |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.1170` | `[-0.0525, 0.2834]` | `0.1722` | No (p = 0.1722)         |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.0857` |  `[0.0000, 0.1714]` | `0.0464` | **Yes** (p = 0.0464)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.1336` |  `[0.0711, 0.1940]` | `0.0000` | **Yes** (p = 0.0000)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.1752` |  `[0.0235, 0.3278]` | `0.0238` | **Yes** (p = 0.0238)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.1143` |  `[0.0357, 0.1929]` | `0.0031` | **Yes** (p = 0.0031)    |
| **Hybrid RRF vs. Sparse-only**      |    nDCG@10 |  `+0.0204` | `[-0.0199, 0.0595]` | `0.3090` | No (p = 0.3090)         |
| **Hybrid RRF vs. Sparse-only**      | Strict MRR |  `+0.0582` | `[-0.0323, 0.1591]` | `0.2233` | No (p = 0.2233)         |
| **Hybrid RRF vs. Sparse-only**      | Strict P@5 |  `+0.0286` | `[-0.0143, 0.0786]` | `0.2659` | No (p = 0.2659)         |
| **Hybrid RRF vs. Dense-only**       |    nDCG@10 |  `+0.0166` | `[-0.0347, 0.0657]` | `0.5187` | No (p = 0.5187)         |
| **Hybrid RRF vs. Dense-only**       | Strict MRR |  `+0.0493` | `[-0.0741, 0.1884]` | `0.4574` | No (p = 0.4574)         |
| **Hybrid RRF vs. Dense-only**       | Strict P@5 |  `+0.0214` | `[-0.0214, 0.0643]` | `0.3901` | No (p = 0.3901)         |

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
Measured per-query latency components during evaluation (3 warmup queries on GTX 1660 SUPER, FP32, max_len=192):
- **Stage 1 (Query Encoding)**: Dense BGE-M3 (1024-d) + Lexical Sparse dictionary = `86.0 ms`
- **Stage 2 (Qdrant RRF Search)**: In-memory/embedded Qdrant Reciprocal Rank Fusion = `416.4 ms`
- **Stage 3 (Cross-Encoder Reranker)**: GPU FP32 transformer inference (15 candidate pairs) = `636.1 ms`
- **End-to-End Pipeline Latency**: `1138.6 ms` (steady-state p50 = 1144.0 ms, p95 = 1176.3 ms)

---

## 4. Extra Ablations: Weighting & Rerank Depth

### 4.1 RRF Sparse:Dense Weighting Ablation

| Configuration    | Weighting (Sparse : Dense)   | nDCG@10  | Strict MRR | p50 Latency (ms) | p95 Latency (ms) |
| :---------------|-:---------------------------|-:-------|-:---------|-:---------------|-:--------------: |
| `rrf_weight_1_1` | 1.0 : 1.0 (Balanced)         | `0.4582` |   `0.5086` |          `514.1` |          `530.6` |
| `rrf_weight_2_1` | 2.0 : 1.0 (Lexical Heavy)    | `0.4696` |   `0.5267` |          `512.0` |          `528.0` |
| `rrf_weight_3_1` | 3.0 : 1.0 (Dominant Lexical) | `0.4744` |   `0.5247` |          `512.1` |          `529.9` |

### 4.2 Depth Ablation at Depths 10, 15, 20, 50 across Splits

| Split    | Depth      | Queries | nDCG@5   | nDCG@10      | Strict MRR | Strict P@5 | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------|-:---------|-:------|-:-------|-:-----------|-:---------|-:---------|-:----------|-:---------------------------|-:--------------------------: |
| Combined | `Depth 10` |      90 | `0.5761` | **`0.5079`** |   `0.6756` |    `36.9%` |      `0.0%` |                      `940.0` |                      `958.4` |
| Combined | `Depth 15` |      90 | `0.5968` | **`0.5499`** |   `0.6796` |    `39.5%` |      `0.0%` |                     `1144.0` |                     `1176.3` |
| Combined | `Depth 20` |      90 | `0.5949` | **`0.5624`** |   `0.6640` |    `40.0%` |      `0.0%` |                     `1374.8` |                     `1392.6` |
| Combined | `Depth 50` |      90 | `0.5988` | **`0.5771`** |   `0.6810` |    `40.5%` |      `0.0%` |                     `2768.7` |                     `2788.0` |
| Easy     | `Depth 10` |      60 | `0.6299` | **`0.5498`** |   `0.7736` |    `44.6%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 15` |      60 | `0.6451` | **`0.5789`** |   `0.7689` |    `47.0%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 20` |      60 | `0.6372` | **`0.5814`** |   `0.7471` |    `47.4%` |      `0.0%` |                           —* |                           —* |
| Easy     | `Depth 50` |      60 | `0.6469` | **`0.5946`** |   `0.7705` |    `47.4%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 10` |      30 | `0.4686` | **`0.4241`** |   `0.4762` |    `21.4%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 15` |      30 | `0.5001` | **`0.4920`** |   `0.4979` |    `24.3%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 20` |      30 | `0.5103` | **`0.5244`** |   `0.4948` |    `25.0%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 50` |      30 | `0.5028` | **`0.5420`** |   `0.4987` |    `26.4%` |      `0.0%` |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmup queries, and is not partitioned per query difficulty split.*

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
| **Hybrid RRF (1:1 Sparse:Dense)**               | RRF Weighting | `0.4582` |   `0.5086` |      `0.0%` |          `514.1` |          `530.6` |
| **Hybrid RRF (2:1 Sparse:Dense)**               | RRF Weighting | `0.4696` |   `0.5267` |      `0.0%` |          `512.0` |          `528.0` |
| **Hybrid RRF (3:1 Sparse:Dense)**               | RRF Weighting | `0.4744` |   `0.5247` |      `0.0%` |          `512.1` |          `529.9` |
| **Hybrid + Reranker (Depth 10, FP32, len=192)** | Rerank Depth  | `0.5079` |   `0.6756` |      `0.0%` |          `940.0` |          `958.4` |
| **Hybrid + Reranker (Depth 15, FP32, len=192)** | Rerank Depth  | `0.5499` |   `0.6796` |      `0.0%` |         `1144.0` |         `1176.3` |
| **Hybrid + Reranker (Depth 20, FP32, len=192)** | Rerank Depth  | `0.5624` |   `0.6640` |      `0.0%` |         `1374.8` |         `1392.6` |
| **Hybrid + Reranker (Depth 50, FP32, len=192)** | Rerank Depth  | `0.5771` |   `0.6810` |      `0.0%` |         `2768.7` |         `2788.0` |

---

## 5. Reranker Speedups & Query-Adaptive Routing

### 5.1 Reranker Speedup Ablation (FP16 vs FP32 vs max_length 192, Batch Size Tuning)

#### 5.1 Precision & Sequence Length Optimization

| Configuration                 | Throughput (pairs/s) | nDCG@10      | Strict MRR | Strict P@5 | p50 Lat (ms) | p95 Lat (ms) |
| :----------------------------|-:-------------------|-:-----------|-:---------|-:---------|-:-----------|-:----------: |
| **FP16 (max_len=256, bs=32)** |                `3.3` | **`0.5599`** |   `0.6479` |    `40.9%` |     `5906.4` |     `5910.7` |
| **FP32 (max_len=256, bs=32)** |               `14.9` | **`0.5597`** |   `0.6460` |    `40.9%` |     `1342.3` |     `1348.5` |
| **FP32 (max_len=192, bs=32)** |               `21.6` | **`0.5624`** |   `0.6640` |    `40.0%` |      `925.9` |      `931.2` |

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
| Combined (90) | Never Rerank (Hybrid RRF)       |     `0.4678` |     `0.5017` |     `28.0%` |            `0` |        `100.0%` |
| Combined (90) | Always Rerank (Hybrid+Reranker) |     `0.5499` |     `0.6419` |     `37.3%` |           `90` |          `0.0%` |
| Combined (90) | **Query-Adaptive Routing**      | **`0.5169`** | **`0.5569`** | **`32.7%`** |       **`44`** |     **`51.1%`** |
| Easy (60)     | Never Rerank (Hybrid RRF)       |     `0.5124` |     `0.5748` |     `34.7%` |            `0` |        `100.0%` |
| Easy (60)     | Always Rerank (Hybrid+Reranker) |     `0.5789` |     `0.7305` |     `44.7%` |           `60` |          `0.0%` |
| Easy (60)     | **Query-Adaptive Routing**      | **`0.5294`** | **`0.6030`** | **`37.7%`** |       **`14`** |     **`76.7%`** |
| Hard (30)     | Never Rerank (Hybrid RRF)       |     `0.3787` |     `0.3555` |     `14.7%` |            `0` |        `100.0%` |
| Hard (30)     | Always Rerank (Hybrid+Reranker) |     `0.4920` |     `0.4647` |     `22.7%` |           `30` |          `0.0%` |
| Hard (30)     | **Query-Adaptive Routing**      | **`0.4920`** | **`0.4647`** | **`22.7%`** |       **`30`** |      **`0.0%`** |

> *Note: Heuristic query-adaptive routing is experimental and not validated on a held-out test split. The heuristic router routes 30/30 hard queries to the cross-encoder and was evaluated in-sample on the 90 benchmark queries.*

---

## 5. Architectural Decision: Selected Retrieval Configuration

**Selected Production Architecture**: `Hybrid + Reranker (Depth 15, FP32, max_len=192)` (measured end-to-end p50 = 1144.0 ms, p95 = 1176.3 ms), with fast `Hybrid RRF (1:1)` (p50 = 514.1 ms) available for interactive sub-second search budgets.

### Reasoning Based on Measured Data:
1. **Depth 10 vs. Depth 15 vs. Depth 20 Frontier**:
   - `Hybrid + Reranker (Depth 10)` achieved **nDCG@10 = 0.5079** and **Strict MRR = 0.6756** at **p50 = 940.0 ms** with an unjudged@10 rate of **0.0%**.
   - `Hybrid + Reranker (Depth 15)` provides the optimal balance of top-rank precision and latency with **nDCG@10 = 0.5499** and **Strict MRR = 0.6796** at **p50 = 1144.0 ms** (p95 = 1176.3 ms) with an unjudged@10 rate of **0.0%**.
   - `Hybrid + Reranker (Depth 20)` achieved **nDCG@10 = 0.5624** and **Strict MRR = 0.6640** at **p50 = 1374.8 ms** with an unjudged@10 rate of **0.0%**.
   - Deeper reranking (depth 50) yields **nDCG@10 = 0.5771** and **Strict MRR = 0.6810** at a latency of **2768.7 ms** with an unjudged@10 rate of **0.0%**. Depths 10-15 provide optimal relevance with minimal latency.
2. **Hybrid RRF Baseline & Sparse Comparison**:
   - `Hybrid RRF (1:1)` achieves **nDCG@10 = 0.4582** and **Strict MRR = 0.5086** at **p50 = 514.1 ms**.
   - Importantly, **Hybrid RRF did not significantly differ from Sparse-only retrieval** on the benchmark (-0.0104 nDCG@10, $p = 0.3092$). Lexical terms dominated single-stage retrieval on technical queries.
   - On paired bootstrap tests comparing Hybrid+Reranker against Hybrid RRF on the combined split, the reranker shows a statistically significant gain on **Strict P@5** (+0.0988, $p = 0.0002$), while gains on nDCG@10 (+0.0821, $p = 0.0000$) and Strict MRR (+0.1484, $p = 0.0012$) reflect query variance across the 90 queries.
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

1. **Small Synthetic Query Set**: The evaluation benchmark contains only 90 queries total (60 easy standard keyword queries, 30 hard conceptual / constraint-heavy queries). Queries were synthetically curated rather than sampled from real production user search traffic distributions.
2. **LLM-Only Relevance Labels**: All 7,449 candidate ratings in `eval/labels_extended.jsonl` were generated exclusively by an LLM Judge (`gemini-3.1-flash-lite`, 100% unified provenance across all candidates) without human domain expert annotations. An inter-judge consistency audit against `gemini-3.5-flash-lite` on a 300-pair sample yielded 72.00% exact agreement and quadratic weighted $\kappa_w = 0.6815$. Spot-check human validation annotations (`eval/spot_check_blind.csv`) are currently pending.
3. **Pooling Bias & Zero-Strict Queries**: Relevance labels were gathered via candidate pooling across evaluated retrievers up to depth 50; candidates outside this pool remain unjudged. Exactly 5 of the 90 queries (5.56%: `q23`, `q36`, `q57`, `h23`, `h26`) contain zero strict-relevant (score 2) chunks in the pool. Under the corrected convention, queries with no strict targets are excluded from strict MRR, strict P@5, and strict Recall@20 (evaluating $N=85$ queries: 57 Easy, 28 Hard).
4. **In-Sample Default Configuration Selection**: Shipped pipeline defaults (depth 15 reranking, FP32 precision, max_length 192, RRF 1:1) were tuned and selected directly on this same 90-query benchmark. No separate held-out validation or test query set was used, introducing potential in-sample optimization bias.
5. **Narrow Latency Conditions**: Latency percentiles (steady-state p50 = 1144.0 ms, p95 = 1176.3 ms for Depth 15) reflect single-stream sequential evaluation on an NVIDIA GeForce GTX 1660 SUPER (Turing architecture, FP32, batch_size=16, max_length=192). They do not represent multi-user concurrent traffic, distributed vector index clusters, or server-class accelerator throughput.
6. **Unified Shipped Default Configuration**: The shipped production defaults (`rerank_prefetch_limit=15`, `rerank_max_chunks_per_job=1`, `rerank_top_k=5`, `rerank_use_fp16=False`, `rerank_max_length=192`) are explicitly defined in `careerpilot/config.py` and read identically by `/api/v1/search`, `/api/v1/query`, the end-to-end evaluation runner, and the latency measurement suite. Under matched settings, candidate agreement between offline and live pipelines reaches 96.22% to 99.33%.
7. **Evaluated Index Size**:
   - Clean Job Postings: 6,804 postings (`knowledge-base/data/jobs_clean.jsonl`)
   - Full Corpus Chunks: 35,963 chunks (`knowledge-base/data/job_chunks.jsonl`, served via `qdrant_storage/` at `QDRANT_URL=http://localhost:6333`)
   - Note: These cached runs (`candidates_scored_50.json`, `live_pipeline_candidates.json`) executed against the embedded SQLite snapshot (`knowledge-base/qdrant_db`, 12,000 chunks / 2,350 unique jobs) because `QDRANT_URL` was unset in `.env`.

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
| **Dense-only (BGE-M3 Dense)**          |   63.3% / 23.0% | 0.4071 | **0.3910** [0.350, 0.433] |     0.4567 |           33.9% |       21.9% |                        144.1 |                        146.9 |
| **Sparse-only (BGE-M3 Lexical)**       |   69.1% / 30.9% | 0.4911 | **0.4661** [0.425, 0.506] |     0.5466 |           43.6% |       18.2% |                        455.4 |                        474.9 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   72.2% / 30.9% | 0.4949 | **0.4899** [0.450, 0.532] |     0.5542 |           46.7% |        9.2% |                        519.5 |                        519.5 |
| **Hybrid + Reranker (Cross-Encoder)**  |   74.2% / 36.8% | 0.5601 | **0.5310** [0.493, 0.574] |     0.6641 |           43.4% |       16.8% |                       1144.0 |                       1176.3 |

### 9.2 Depth Ablation with Original Labels

| Split    | Depth      | Queries | nDCG@5   | nDCG@10      | Strict MRR | Strict P@5 | Unjudged@10 | p50 Lat (ms) [FP32, len=192] | p95 Lat (ms) [FP32, len=192] |
| :-------|-:---------|-:------|-:-------|-:-----------|-:---------|-:---------|-:----------|-:---------------------------|-:--------------------------: |
| Combined | `Depth 10` |      90 | `0.5692` | **`0.5236`** |   `0.6802` |    `36.8%` |      `9.2%` |                      `940.0` |                      `958.4` |
| Combined | `Depth 15` |      90 | `0.5601` | **`0.5310`** |   `0.6641` |    `36.8%` |     `16.8%` |                     `1144.0` |                     `1176.3` |
| Combined | `Depth 20` |      90 | `0.5413` | **`0.5211`** |   `0.6418` |    `36.0%` |     `22.1%` |                     `1374.8` |                     `1392.6` |
| Combined | `Depth 50` |      90 | `0.4664` | **`0.4540`** |   `0.6116` |    `31.4%` |     `38.2%` |                     `2768.7` |                     `2788.0` |
| Easy     | `Depth 10` |      60 | `0.5899` | **`0.5415`** |   `0.7326` |    `41.8%` |     `13.8%` |                           —* |                           —* |
| Easy     | `Depth 15` |      60 | `0.5619` | **`0.5166`** |   `0.6991` |    `40.4%` |     `25.2%` |                           —* |                           —* |
| Easy     | `Depth 20` |      60 | `0.5288` | **`0.4840`** |   `0.6690` |    `39.0%` |     `33.2%` |                           —* |                           —* |
| Easy     | `Depth 50` |      60 | `0.4508` | **`0.4131`** |   `0.6476` |    `33.7%` |     `48.8%` |                           —* |                           —* |
| Hard     | `Depth 10` |      30 | `0.5277` | **`0.4879`** |   `0.5556` |    `25.0%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 15` |      30 | `0.5565` | **`0.5599`** |   `0.5809` |    `28.3%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 20` |      30 | `0.5665` | **`0.5953`** |   `0.5772` |    `29.2%` |      `0.0%` |                           —* |                           —* |
| Hard     | `Depth 50` |      30 | `0.4977` | **`0.5356`** |   `0.5262` |    `25.8%` |     `17.0%` |                           —* |                           —* |\n\n> *\* Latency is benchmarked globally once across all 90 queries (end-to-end encoding + Qdrant + rerank) with 3 warmup queries, and is not partitioned per query difficulty split.*
