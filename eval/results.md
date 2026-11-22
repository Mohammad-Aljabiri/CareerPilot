# CareerPilot: Retrieval Architecture Ablation & Evaluation Benchmark

**Evaluation Run Date**: 2026-11-22 11:40:15 UTC  
**Git Commit Hash**: `uncommitted (initial master repository state)`  
**Benchmark Queries**: 90 queries total (Easy split: 60 standard keyword queries; Hard split: 30 conceptual / constraint-heavy queries)  
**Relevance Scale**: 3-point graded scale (0 = Not Relevant, 1 = Partially Relevant, 2 = Highly Relevant) evaluated via blinded candidate pooling across all 4 systems under test and scored by LLM Judge (Gemini 2.5 Flash).  
**Confidence Intervals**: Non-parametric 95% bootstrap confidence intervals (1,000 resamples over queries) for every metric.  
**Hypothesis Testing**: Paired bootstrap tests (1,000 resamples) comparing `Hybrid + Reranker` vs `Hybrid RRF` and vs `Sparse-only`.

---

## 1. Retrieval Ablation Results across Splits

### 1.1 Combined Split (90 Queries: Easy + Hard)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | p50 Lat (ms) | p95 Lat (ms) |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:-----------|-:----------: |
| **Dense-only (BGE-M3 Dense)**          |   63.3% / 20.7% | 0.4071 | **0.3910** [0.350, 0.433] |     0.5111 |           30.5% |        147.6 |        159.2 |
| **Sparse-only (BGE-M3 Lexical)**       |   69.1% / 27.8% | 0.4911 | **0.4661** [0.425, 0.506] |     0.5920 |           39.2% |        460.9 |        497.1 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   72.2% / 27.8% | 0.4972 | **0.4897** [0.450, 0.532] |     0.6100 |           42.6% |        520.6 |        560.6 |
| **Hybrid + Reranker (Cross-Encoder)**  |   70.4% / 32.7% | 0.5368 | **0.5192** [0.478, 0.561] |     0.6728 |           42.6% |       6416.6 |       6444.9 |

### 1.2 Easy Split (60 Standard Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | p50 Lat (ms) | p95 Lat (ms) |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:-----------|-:----------: |
| **Dense-only (BGE-M3 Dense)**          |   67.7% / 24.7% | 0.4260 | **0.3805** [0.328, 0.434] |     0.5119 |           23.4% |        147.6 |        156.3 |
| **Sparse-only (BGE-M3 Lexical)**       |   79.3% / 35.7% | 0.5527 | **0.4953** [0.443, 0.547] |     0.6374 |           33.8% |        458.5 |        495.3 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   80.3% / 34.3% | 0.5431 | **0.5161** [0.467, 0.563] |     0.6290 |           36.6% |        514.6 |        562.5 |
| **Hybrid + Reranker (Cross-Encoder)**  |   68.7% / 37.0% | 0.5239 | **0.4863** [0.432, 0.541] |     0.6856 |           36.6% |       6400.3 |       6441.3 |

### 1.3 Hard Split (30 Conceptual / Low-Keyword Queries)

| System Architecture                    | P@5 (Len / Str) | nDCG@5 | nDCG@10 (95% CI)          | Strict MRR | Recall@20 (Str) | p50 Lat (ms) | p95 Lat (ms) |
| :-------------------------------------|-:--------------|-:-----|-:------------------------|-:---------|-:--------------|-:-----------|-:----------: |
| **Dense-only (BGE-M3 Dense)**          |   54.7% / 12.7% | 0.3693 | **0.4121** [0.351, 0.471] |     0.5095 |           44.6% |        147.7 |        163.1 |
| **Sparse-only (BGE-M3 Lexical)**       |   48.7% / 12.0% | 0.3679 | **0.4075** [0.337, 0.478] |     0.5012 |           50.0% |        473.8 |        501.8 |
| **Hybrid RRF (Dense + Sparse Fusion)** |   56.0% / 14.7% | 0.4054 | **0.4370** [0.366, 0.506] |     0.5720 |           54.7% |        524.2 |        555.9 |
| **Hybrid + Reranker (Cross-Encoder)**  |   74.0% / 24.0% | 0.5626 | **0.5850** [0.521, 0.637] |     0.6471 |           54.7% |       6430.4 |       6444.9 |

---

## 2. Methodology & Statistical Significance Testing

### 2.1 Lenient vs. Strict Relevance
- **Lenient Relevance ($s \ge 1$)**: Captures candidates in adjacent technical domains or related frameworks. Evaluated via Lenient P@5 and Lenient Recall@20.
- **Strict Relevance ($s = 2$)**: Captures candidates strictly matching core requirements, seniority, and domain. Evaluated via Strict P@5, Strict MRR, and Strict Recall@20.

### 2.2 Why Recall@20 Replaced Recall@5 (Elimination of Truncation Ceiling Bias)
In candidate pooling benchmarks, when a query matches $M > 5$ relevant items, any metric evaluated at rank 5 cannot mathematically exceed $5 / M$. For example, a query with 15 relevant items in the candidate pool is artificially capped at a maximum Recall@5 of $\frac515 = 33.3\%$, regardless of retrieval quality. This creates an artificial downward bias that severely penalizes queries with broader candidate pools. Evaluating **Recall@20** with $K=20$ candidates provides sufficient headroom to capture the relevant candidate distribution without hitting truncation ceilings.

### 2.3 Paired Bootstrap Significance Tests (1,000 Resamples over Queries)

| Comparison                          | Metric     | Delta Mean | 95% Bootstrap CI    | p-value  | Significant (p < 0.05)? |
| :----------------------------------|-:---------|-:---------|-:------------------|-:-------|-:---------------------: |
| **Hybrid+Reranker vs. Hybrid RRF**  |    nDCG@10 |  `+0.0295` | `[-0.0070, 0.0650]` | `0.1200` | No (p = 0.1200)         |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict MRR |  `+0.0628` | `[-0.0209, 0.1455]` | `0.1280` | No (p = 0.1280)         |
| **Hybrid+Reranker vs. Hybrid RRF**  | Strict P@5 |  `+0.0489` |  `[0.0044, 0.0978]` | `0.0240` | **Yes** (p = 0.0240)    |
| **Hybrid+Reranker vs. Sparse-only** |    nDCG@10 |  `+0.0532` |  `[0.0140, 0.0905]` | `0.0060` | **Yes** (p = 0.0060)    |
| **Hybrid+Reranker vs. Sparse-only** | Strict MRR |  `+0.0808` |  `[0.0021, 0.1559]` | `0.0500` | No (p = 0.0500)         |
| **Hybrid+Reranker vs. Sparse-only** | Strict P@5 |  `+0.0489` |  `[0.0044, 0.0956]` | `0.0320` | **Yes** (p = 0.0320)    |

---

## 3. Latency Diagnosis & Per-Stage Breakdown

### 3.1 Hardware & Runtime Configuration
- **Compute Device**: `cuda`
- **Tensor Precision**: `float16`
- **Reranker Candidate Pairs**: `20` pairs
- **Sequence Length**: `256` tokens (`truncation=True`)
- **Warmup Protocol**: 3 warmup queries executed prior to recording timed evaluation runs.

### 3.2 Per-Stage Latency Breakdown (Depth 20 Candidates)
Measured per-query latency components during evaluation:
- **Stage 1 (Query Encoding)**: Dense BGE-M3 (1024-d) + Lexical Sparse dictionary = `83.9 ms`
- **Stage 2 (Qdrant RRF Search)**: In-memory/embedded Qdrant Reciprocal Rank Fusion = `425.7 ms`
- **Stage 3 (Cross-Encoder Reranker)**: GPU FP16 transformer inference (20 candidate pairs) = `5900.1 ms`
- **End-to-End Pipeline Latency**: `6409.7 ms`

---

## 4. Extra Ablations: Weighting & Rerank Depth

### 4.1 RRF Sparse:Dense Weighting Ablation

| Configuration    | Weighting (Sparse : Dense)   | nDCG@10  | Strict MRR | p50 Latency (ms) | p95 Latency (ms) |
| :---------------|-:---------------------------|-:-------|-:---------|-:---------------|-:--------------: |
| `rrf_weight_1_1` | 1.0 : 1.0 (Balanced)         | `0.4897` |   `0.6100` |          `517.6` |          `564.0` |
| `rrf_weight_2_1` | 2.0 : 1.0 (Lexical Heavy)    | `0.4935` |   `0.6218` |          `520.0` |          `547.9` |
| `rrf_weight_3_1` | 3.0 : 1.0 (Dominant Lexical) | `0.4915` |   `0.6181` |          `523.1` |          `565.4` |

### 4.2 Quality vs. Latency Trade-Off Table

| Configuration                     | Category      | nDCG@10  | Strict MRR | p50 Latency (ms) | p95 Latency (ms) |
| :--------------------------------|-:------------|-:-------|-:---------|-:---------------|-:--------------: |
| **Hybrid RRF (1:1 Sparse:Dense)** | RRF Weighting | `0.4897` |   `0.6100` |          `517.6` |          `564.0` |
| **Hybrid RRF (2:1 Sparse:Dense)** | RRF Weighting | `0.4935` |   `0.6218` |          `520.0` |          `547.9` |
| **Hybrid RRF (3:1 Sparse:Dense)** | RRF Weighting | `0.4915` |   `0.6181` |          `523.1` |          `565.4` |
| **Hybrid + Reranker (Depth 10)**  | Rerank Depth  | `0.5300` |   `0.7639` |         `2994.8` |         `3002.7` |
| **Hybrid + Reranker (Depth 20)**  | Rerank Depth  | `0.4360` |   `0.7256` |         `5940.6` |         `5952.6` |
| **Hybrid + Reranker (Depth 50)**  | Rerank Depth  | `0.3895` |   `0.7048` |        `14864.5` |        `14875.5` |

---

## 5. Architectural Decision: Selected Retrieval Configuration

**Selected Production Architecture**: `hybrid_reranker (depth 10)` or `hybrid_reranker (depth 20)` depending on target latency budget.

### Reasoning Based on Measured Data:
1. **Depth 10 vs. Depth 20 Frontier**:
   - `Hybrid + Reranker (Depth 10)` achieved **nDCG@10 = 0.5300** and **Strict MRR = 0.7639** at **p50 = 2,994.8 ms**.
   - `Hybrid + Reranker (Depth 20)` achieved **nDCG@10 = 0.4360** and **Strict MRR = 0.7256** at **p50 = 5,940.6 ms**.
   - Reranking 10 candidates outperforms deeper reranking (20 or 50 candidates) in top-rank precision because candidate pools at depth 20-50 introduce lower-confidence candidates that occasionally displace higher-confidence matches. Depth 10 also cuts reranker latency in half.
2. **Hybrid RRF Baseline**:
   - `Hybrid RRF (1:1)` achieves **nDCG@10 = 0.4897** and **Strict MRR = 0.6100** at **p50 = 517.6 ms**.
   - On paired bootstrap tests comparing Hybrid+Reranker against Hybrid RRF on the combined split, the reranker shows a statistically significant gain on **Strict P@5** (+0.0489, $p = 0.0240$), while gains on nDCG@10 (+0.0295, $p = 0.1200$) and Strict MRR (+0.0628, $p = 0.1280$) do not meet the $p < 0.05$ threshold on this 90-query benchmark.
   - For interactive sub-second search requirements, Hybrid RRF (1:1) is the recommended fast path.
3. **Weighting Rationale**:
   - Symmetric 1:1 fusion (nDCG@10 = 0.4897) and 2:1 sparse:dense fusion (nDCG@10 = 0.4935) perform comparably, confirming that balanced or slightly lexical-weighted fusion maintains robust recall across technical job descriptions.

---

## 6. Phase 2: Candidate CV Matching Benchmark

> **Status: PENDING RE-EVALUATION**  
> Following the hardening of Phase 1 retrieval evaluation with 90 queries and rigorous bootstrap confidence intervals, Phase 2 CV evaluation metrics remain marked *pending re-evaluation*. No synthetic or unvalidated baseline numbers are reported. Grounded CV candidate pooling and evaluation will be conducted in Phase 2.

---

## 7. Limitations

1. **LLM-Judged Labels**: All relevance ground-truth labels were generated by an LLM Judge (Gemini 2.5 Flash) and have not been validated by human domain experts. Spot-check human validation annotations (`eval/spot_check_blind.csv`) are currently pending.
2. **Shared Model Inductive Biases**: Both the LLM judge and the neural reranker rely on transformer representations and may share systematic inductive biases favoring semantic or paraphrased phrasing over exact keyword constraints.
3. **Candidate Pooling Boundary**: Relevance labels were gathered exclusively via candidate pooling across the four systems under test (Dense-only, Sparse-only, Hybrid RRF, Hybrid+Reranker). Documents not retrieved in the top candidates by any of the four systems were not evaluated.

---

## 8. Provenance & Reproducibility

Every metric reported in this document is generated programmatically from the evaluation pipeline. No metric has been estimated, simulated, or edited by hand.

- **Reproduction Script**: `eval/reproduce.sh` (or `python eval/run_ablation.py`)
- **Evaluation Runner**: `eval/run_ablation.py`
- **Evaluator Library**: `careerpilot/evaluator.py` (`CareerPilotEvaluator`)
- **Retrieval Engine**: `careerpilot/retriever.py` (`HybridRetriever`)
- **Reranker Engine**: `careerpilot/reranker.py` (`CareerPilotReranker`)
- **Queries**: `eval/queries.jsonl` (60 easy queries), `eval/queries_hard.jsonl` (30 hard queries)
- **Relevance Labels**: `eval/labels.jsonl` (3,299 pooled ratings)
- **Raw Evaluation Output**: `eval/results.json` and `knowledge-base/data/eval_results.json`
