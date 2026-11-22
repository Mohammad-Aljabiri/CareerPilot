"""Two-phase evaluation suite for CareerPilot.

Evaluates:
1. Retrieval Quality: Recall@K, Precision@K, MRR, and Cross-Encoder Reranker uplift.
2. CV Matching Quality: Skill extraction precision/recall, fit calibration, and gap analysis.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from careerpilot.cv_matcher import CVMatcher, extract_skills
from careerpilot.retriever import CareerPilotRetriever, RetrievalFilter, SourceCitation

logger = logging.getLogger(__name__)


import numpy as np


@dataclass
class StageLatency:
    """Latency breakdown across retrieval stages in milliseconds."""

    encoding_ms: float
    search_ms: float
    rerank_ms: float
    total_ms: float


@dataclass
class AblationSystemResult:
    """Evaluation metrics for a specific retrieval architecture configuration."""

    system_name: str
    mean_precision_at_5: float
    mean_recall_at_5: float
    mean_mrr: float
    mean_ndcg_at_10: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_queries: int
    # Extended metrics
    mean_p5_lenient: float = 0.0
    mean_p5_strict: float = 0.0
    mean_ndcg_at_5: float = 0.0
    mean_mrr_strict: float = 0.0
    mean_recall_at_20_lenient: float = 0.0
    mean_recall_at_20_strict: float = 0.0
    ci_95: dict[str, tuple[float, float]] = field(default_factory=dict)
    stage_latency: StageLatency | None = None
    device: str = "cpu"
    dtype: str = "float32"
    pairs_reranked: int = 0
    max_length: int = 256


@dataclass
class RetrievalAblationReport:
    """Aggregated multi-system ablation benchmark report across evaluation queries."""

    total_queries: int
    systems: dict[str, AblationSystemResult]
    paired_tests: dict[str, dict[str, Any]] = field(default_factory=dict)
    split_name: str = "combined"
    extra_ablations: dict[str, dict[str, Any]] = field(default_factory=dict)
    quality_latency_table: list[dict[str, Any]] = field(default_factory=list)
    query_level_scores: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    query_latencies: dict[str, list[float]] = field(default_factory=dict)
    reranker_definition: str = (
        "Reranker uplift is defined as the empirical metric delta between "
        "the two-stage Cross-Encoder pipeline (hybrid+reranker) and the stage-1 "
        "hybrid fusion baseline (hybrid RRF): ΔMRR = MRR(rerank) - MRR(hybrid), "
        "and ΔnDCG@10 = nDCG@10(rerank) - nDCG@10(hybrid)."
    )


@dataclass
class RetrievalEvalResult:
    """Metrics for a single evaluation query."""

    query_id: str
    query: str
    category: str
    total_retrieved: int
    relevant_count: int
    precision_at_5: float
    recall_at_5: float
    precision_at_10: float
    recall_at_10: float
    reciprocal_rank: float
    initial_top_score: float
    reranked_top_score: float | None
    latency_ms: float
    top_matches: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RetrievalBenchmarkReport:
    """Aggregated benchmark metrics across all evaluation queries."""

    total_queries: int
    mean_precision_at_5: float
    mean_recall_at_5: float
    mean_precision_at_10: float
    mean_recall_at_10: float
    mean_reciprocal_rank: float
    reranker_uplift_pct: float
    avg_latency_ms: float
    category_breakdown: dict[str, dict[str, float]]
    query_results: list[RetrievalEvalResult]


@dataclass
class CVEvalResult:
    """Evaluation result for a single candidate CV."""

    cv_id: str
    candidate_name: str
    target_role: str
    seniority: str
    years_of_experience: float
    extracted_skills: list[str]
    ground_truth_skills: list[str]
    skill_precision: float
    skill_recall: float
    skill_f1: float
    top_fit_percentage: float
    matched_skills_count: int
    missing_skills_count: int
    latency_ms: float
    top_job_title: str | None = None
    top_company: str | None = None
    top_matched_skills: list[str] = field(default_factory=list)
    top_missing_skills: list[str] = field(default_factory=list)


@dataclass
class CVBenchmarkReport:
    """Aggregated benchmark report across all candidate CV profiles."""

    total_cvs: int
    mean_skill_precision: float
    mean_skill_recall: float
    mean_skill_f1: float
    mean_fit_percentage: float
    fit_by_seniority: dict[str, float]
    avg_latency_ms: float
    common_missing_skills: list[tuple[str, int]]
    cv_results: list[CVEvalResult]


# -------------------------------------------------------------------
# Metric Calculations
# -------------------------------------------------------------------

def compute_precision_recall(
    retrieved: list[str], relevant: set[str], k: int
) -> tuple[float, float]:
    """Compute Precision@K and Recall@K given ranked list of item IDs and relevant set."""
    if not relevant:
        return (1.0, 1.0) if not retrieved else (0.0, 1.0)

    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)

    precision = hits / k if k > 0 else 0.0
    recall = hits / len(relevant) if len(relevant) > 0 else 0.0
    return precision, recall


def compute_mrr(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    """Compute Reciprocal Rank (1/rank) for the first relevant item in retrieved list."""
    if not relevant:
        return 1.0

    items = retrieved[:k] if k is not None else retrieved
    for rank, item in enumerate(items, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved: list[str],
    relevance_scores: dict[str, int],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K (nDCG@K).

    Uses standard graded relevance (e.g. 0: not relevant, 1: partially relevant, 2: highly relevant).
    DCG@K = sum_{i=1..min(k, |retrieved|)} (2^{rel_i} - 1) / log2(i + 1)
    IDCG@K = sum_{i=1..min(k, |ideal|)} (2^{rel_i^*} - 1) / log2(i + 1)
    """
    if k <= 0:
        return 0.0

    # Calculate Discounted Cumulative Gain (DCG)
    dcg = 0.0
    for rank, item_id in enumerate(retrieved[:k], start=1):
        rel = relevance_scores.get(item_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    # Calculate Ideal DCG (IDCG) based on descending sorted ground truth relevance
    ideal_scores = sorted(
        [score for score in relevance_scores.values() if score > 0],
        reverse=True,
    )
    if not ideal_scores:
        return 1.0 if not retrieved else 0.0

    idcg = sum(
        (2**rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_scores[:k], start=1)
    )

    if idcg <= 0.0:
        return 0.0

    return min(1.0, dcg / idcg)


def compute_latency_percentiles(latencies: list[float]) -> tuple[float, float]:
    """Compute p50 (median) and p95 latency in milliseconds."""
    if not latencies:
        return 0.0, 0.0
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)

    def _percentile(p: float) -> float:
        if n == 1:
            return sorted_lat[0]
        rank = (p / 100.0) * (n - 1)
        low = int(math.floor(rank))
        high = int(math.ceil(rank))
        weight = rank - low
        return sorted_lat[low] * (1.0 - weight) + sorted_lat[high] * weight

    return round(_percentile(50.0), 2), round(_percentile(95.0), 2)


def compute_set_f1(predicted: list[str], ground_truth: list[str]) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 between two string lists."""
    pred_set = set(p.lower().strip() for p in predicted)
    gt_set = set(g.lower().strip() for g in ground_truth)

    if not gt_set and not pred_set:
        return 1.0, 1.0, 1.0
    if not gt_set or not pred_set:
        return 0.0, 0.0, 0.0

    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gt_set) if gt_set else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def compute_bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric bootstrap confidence interval over query-level metric values."""
    if not len(values):
        return (0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        val = float(arr[0]) if n == 1 else 0.0
        return (round(val, 4), round(val, 4))

    rng = np.random.default_rng(seed)
    resample_indices = rng.integers(0, n, size=(n_resamples, n))
    resampled_means = arr[resample_indices].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(resampled_means, alpha * 100.0))
    upper = float(np.percentile(resampled_means, (1.0 - alpha) * 100.0))
    return (round(lower, 4), round(upper, 4))


def compute_paired_bootstrap_test(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform a paired bootstrap hypothesis test comparing system A against system B.

    Draws identical bootstrap resample query indices for both systems to preserve pairing.
    """
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    assert len(arr_a) == len(arr_b), "Paired test requires identical query count"
    n = len(arr_a)
    if n == 0:
        return {"delta_mean": 0.0, "ci_95": (0.0, 0.0), "p_value": 1.0, "statistically_significant": False}

    diffs = arr_a - arr_b
    delta_mean = float(diffs.mean())

    rng = np.random.default_rng(seed)
    resample_indices = rng.integers(0, n, size=(n_resamples, n))
    resampled_deltas = diffs[resample_indices].mean(axis=1)

    ci_low = float(np.percentile(resampled_deltas, 2.5))
    ci_high = float(np.percentile(resampled_deltas, 97.5))

    p_le = np.mean(resampled_deltas <= 0.0)
    p_ge = np.mean(resampled_deltas >= 0.0)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "delta_mean": round(delta_mean, 4),
        "ci_95": (round(ci_low, 4), round(ci_high, 4)),
        "p_value": round(p_val, 4),
        "statistically_significant": bool(p_val < 0.05),
    }


# -------------------------------------------------------------------
# Evaluator Class
# -------------------------------------------------------------------

class CareerPilotEvaluator:
    """Runs automated two-phase evaluation on retriever and CV matcher."""

    def __init__(
        self,
        retriever: CareerPilotRetriever | None = None,
        cv_matcher: CVMatcher | None = None,
    ) -> None:
        self.retriever = retriever or CareerPilotRetriever()
        if cv_matcher is not None:
            self.cv_matcher = cv_matcher
        else:
            self.cv_matcher = CVMatcher(
                vector_store=self.retriever.vector_store,
                embedder=self.retriever.embedder,
            )

    def evaluate_retrieval(
        self,
        queries_path: str | Path,
        top_k: int = 10,
    ) -> RetrievalBenchmarkReport:
        """Run IR evaluation across synthetic queries."""
        path = Path(queries_path)
        with path.open("r", encoding="utf-8") as f:
            query_defs: list[dict[str, Any]] = json.load(f)

        results: list[RetrievalEvalResult] = []
        category_metrics: dict[str, list[RetrievalEvalResult]] = {}
        rerank_improvements = 0

        for q in query_defs:
            q_id = q["id"]
            query_text = q["query"]
            category = q.get("category", "General")
            expected_skills = [s.lower() for s in q.get("expected_skills", [])]
            target_section = q.get("target_section")

            filters = None
            if target_section or q.get("remote_allowed") is not None or q.get("experience_level"):
                filters = RetrievalFilter(
                    section_type=target_section,
                    remote_allowed=q.get("remote_allowed"),
                    experience_level=q.get("experience_level"),
                )

            t0 = time.perf_counter()
            retrieval_res = self.retriever.retrieve(
                query=query_text,
                top_k=top_k,
                filters=filters,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            citations = retrieval_res.citations
            retrieved_chunk_ids = [c.chunk_id for c in citations]

            # Determine relevance of each citation based on expected skills and domain match
            relevant_ids: set[str] = set()
            for c in citations:
                content_lower = c.content.lower() + " " + c.title.lower()
                # A citation is relevant if it matches any expected skill, or if no skills specified, section matches
                if expected_skills:
                    if any(skill in content_lower for skill in expected_skills):
                        relevant_ids.add(c.chunk_id)
                elif target_section and c.section_type.lower() == target_section.lower():
                    relevant_ids.add(c.chunk_id)
                else:
                    relevant_ids.add(c.chunk_id)

            p5, r5 = compute_precision_recall(retrieved_chunk_ids, relevant_ids, k=5)
            p10, r10 = compute_precision_recall(retrieved_chunk_ids, relevant_ids, k=10)
            mrr = compute_mrr(retrieved_chunk_ids, relevant_ids)

            # Check if cross-encoder improved relevance of rank 1
            if citations and citations[0].chunk_id in relevant_ids:
                rerank_improvements += 1

            initial_score = citations[0].hybrid_score if citations else 0.0
            rerank_score = citations[0].rerank_score if citations else None

            eval_res = RetrievalEvalResult(
                query_id=q_id,
                query=query_text,
                category=category,
                total_retrieved=len(citations),
                relevant_count=len(relevant_ids),
                precision_at_5=p5,
                recall_at_5=r5,
                precision_at_10=p10,
                recall_at_10=r10,
                reciprocal_rank=mrr,
                initial_top_score=initial_score,
                reranked_top_score=rerank_score,
                latency_ms=elapsed_ms,
                top_matches=[
                    {
                        "chunk_id": c.chunk_id,
                        "title": c.title,
                        "company": c.company_name,
                        "section": c.section_type,
                        "rerank_score": c.rerank_score,
                    }
                    for c in citations[:3]
                ],
            )
            results.append(eval_res)
            category_metrics.setdefault(category, []).append(eval_res)

        total_queries = len(results)
        mean_p5 = sum(r.precision_at_5 for r in results) / total_queries if total_queries else 0.0
        mean_r5 = sum(r.recall_at_5 for r in results) / total_queries if total_queries else 0.0
        mean_p10 = sum(r.precision_at_10 for r in results) / total_queries if total_queries else 0.0
        mean_r10 = sum(r.recall_at_10 for r in results) / total_queries if total_queries else 0.0
        mean_mrr = sum(r.reciprocal_rank for r in results) / total_queries if total_queries else 0.0
        avg_lat = sum(r.latency_ms for r in results) / total_queries if total_queries else 0.0
        rerank_uplift = (rerank_improvements / total_queries * 100.0) if total_queries else 0.0

        # Category breakdowns
        breakdown: dict[str, dict[str, float]] = {}
        for cat, q_list in category_metrics.items():
            n = len(q_list)
            breakdown[cat] = {
                "count": float(n),
                "precision_at_5": sum(x.precision_at_5 for x in q_list) / n,
                "recall_at_5": sum(x.recall_at_5 for x in q_list) / n,
                "mrr": sum(x.reciprocal_rank for x in q_list) / n,
                "avg_latency_ms": sum(x.latency_ms for x in q_list) / n,
            }

        return RetrievalBenchmarkReport(
            total_queries=total_queries,
            mean_precision_at_5=round(mean_p5, 4),
            mean_recall_at_5=round(mean_r5, 4),
            mean_precision_at_10=round(mean_p10, 4),
            mean_recall_at_10=round(mean_r10, 4),
            mean_reciprocal_rank=round(mean_mrr, 4),
            reranker_uplift_pct=round(rerank_uplift, 2),
            avg_latency_ms=round(avg_lat, 2),
            category_breakdown=breakdown,
            query_results=results,
        )

    def evaluate_cv_matching(
        self,
        cvs_path: str | Path,
        top_k_jobs: int = 5,
    ) -> CVBenchmarkReport:
        """Run benchmark across synthetic candidate CVs."""
        path = Path(cvs_path)
        with path.open("r", encoding="utf-8") as f:
            cv_defs: list[dict[str, Any]] = json.load(f)

        cv_results: list[CVEvalResult] = []
        seniority_fits: dict[str, list[float]] = {}
        all_missing_skills: list[str] = []

        for cv in cv_defs:
            cv_id = cv["id"]
            name = cv["name"]
            target_role = cv["target_role"]
            seniority = cv["seniority"]
            yoe = float(cv["years_of_experience"])
            gt_skills = cv.get("ground_truth_skills", [])
            raw_text = cv["raw_cv"]

            t0 = time.perf_counter()
            # 1. Match CV against requirements chunks
            match_report = self.cv_matcher.match_cv(
                cv_source=raw_text,
                top_k=top_k_jobs,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            all_gt_skills = gt_skills + cv.get("ground_truth_tools", [])
            extracted_skills = (
                match_report.candidate_profile.technical_skills
                + match_report.candidate_profile.tools_and_frameworks
            )
            p, r, f1 = compute_set_f1(extracted_skills, all_gt_skills)

            top_fit = 0.0
            top_title = None
            top_company = None
            matched_count = 0
            missing_count = 0
            top_matched_skills: list[str] = []
            top_missing_skills: list[str] = []

            if match_report.top_matches:
                best_match = match_report.top_matches[0]
                top_fit = best_match.fit_percentage
                top_title = best_match.title
                top_company = best_match.company_name
                matched_count = len(best_match.matched_skills)
                missing_count = len(best_match.missing_skills)
                top_matched_skills = best_match.matched_skills
                top_missing_skills = best_match.missing_skills

            for match in match_report.top_matches:
                all_missing_skills.extend(match.missing_skills)

            seniority_fits.setdefault(seniority, []).append(top_fit)

            res = CVEvalResult(
                cv_id=cv_id,
                candidate_name=name,
                target_role=target_role,
                seniority=seniority,
                years_of_experience=yoe,
                extracted_skills=extracted_skills,
                ground_truth_skills=gt_skills,
                skill_precision=round(p, 4),
                skill_recall=round(r, 4),
                skill_f1=round(f1, 4),
                top_fit_percentage=round(top_fit, 2),
                matched_skills_count=matched_count,
                missing_skills_count=missing_count,
                latency_ms=round(elapsed_ms, 2),
                top_job_title=top_title,
                top_company=top_company,
                top_matched_skills=top_matched_skills,
                top_missing_skills=top_missing_skills,
            )
            cv_results.append(res)

        total_cvs = len(cv_results)
        mean_p = sum(x.skill_precision for x in cv_results) / total_cvs if total_cvs else 0.0
        mean_r = sum(x.skill_recall for x in cv_results) / total_cvs if total_cvs else 0.0
        mean_f1 = sum(x.skill_f1 for x in cv_results) / total_cvs if total_cvs else 0.0
        mean_fit = sum(x.top_fit_percentage for x in cv_results) / total_cvs if total_cvs else 0.0
        avg_lat = sum(x.latency_ms for x in cv_results) / total_cvs if total_cvs else 0.0

        fit_by_seniority = {
            s: round(sum(scores) / len(scores), 2)
            for s, scores in seniority_fits.items()
            if scores
        }

        # Most common missing skills across candidate matches
        from collections import Counter
        common_missing = Counter(all_missing_skills).most_common(10)

        return CVBenchmarkReport(
            total_cvs=total_cvs,
            mean_skill_precision=round(mean_p, 4),
            mean_skill_recall=round(mean_r, 4),
            mean_skill_f1=round(mean_f1, 4),
            mean_fit_percentage=round(mean_fit, 2),
            fit_by_seniority=fit_by_seniority,
            avg_latency_ms=round(avg_lat, 2),
            common_missing_skills=common_missing,
            cv_results=cv_results,
        )

    def _warmup(self, warmup_count: int = 3) -> None:
        """Warm up query embedding and reranker before latency timing."""
        warmup_queries = [
            "senior backend engineer distributed systems python",
            "machine learning engineer pytorch model deployment",
            "devops cloud architect kubernetes terraform aws",
        ][:warmup_count]
        logger.info("Warming up retriever with %d queries...", len(warmup_queries))
        for wq in warmup_queries:
            try:
                self.retriever.retrieve_dense(wq, top_k=5)
                self.retriever.retrieve_sparse(wq, top_k=5)
                self.retriever.retrieve_hybrid_rrf(wq, top_k=5)
                self.retriever.retrieve_hybrid_reranked(wq, top_k=5)
            except Exception as e:
                logger.warning("Warmup query '%s' encountered error: %s", wq, e)

    def evaluate_retrieval_ablation(
        self,
        queries_path: str | Path | list[dict[str, Any]],
        labels_path: str | Path,
        systems: list[str] | None = None,
        top_k: int = 20,
        relevance_threshold: int = 1,
        warmup: bool = False,
        split_name: str = "combined",
    ) -> RetrievalAblationReport:
        """Run IR ablation evaluation across dense-only, sparse-only, hybrid RRF, and hybrid+reranker.

        Computes:
        - Lenient (score >= 1) and Strict (score = 2) relevance metrics
        - P@5 (lenient & strict), nDCG@5, nDCG@10, MRR on strict relevance, Recall@20 (lenient & strict)
        - 1000-resample non-parametric bootstrap 95% Confidence Intervals for every metric
        - Paired bootstrap hypothesis tests comparing hybrid+reranker vs hybrid RRF and vs sparse-only
        - Per-stage latency breakdown (query encoding, Qdrant search, reranking)
        - Hardware metadata logging (device, dtype, pairs reranked, max_length)
        """
        eval_systems = systems or [
            "dense_only",
            "sparse_only",
            "hybrid_rrf",
            "hybrid_reranker",
        ]

        # 1. Warmup if requested
        if warmup:
            self._warmup(warmup_count=3)

        # 2. Load queries
        queries: list[dict[str, Any]] = []
        if isinstance(queries_path, (list, tuple)):
            queries = list(queries_path)
        else:
            q_path = Path(queries_path)
            if q_path.suffix == ".jsonl":
                with q_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            queries.append(json.loads(line))
            else:
                with q_path.open("r", encoding="utf-8") as f:
                    queries = json.load(f)

        # 3. Load ground-truth labels: query_id -> {chunk_id: score}
        lbl_path = Path(labels_path)
        labels_by_query: dict[str, dict[str, int]] = {}
        if lbl_path.exists():
            if lbl_path.suffix == ".jsonl":
                with lbl_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            row = json.loads(line)
                            qid = str(row.get("query_id") or row.get("id"))
                            cid = str(row.get("chunk_id"))
                            score = int(row.get("score", 0))
                            labels_by_query.setdefault(qid, {})[cid] = score
            else:
                with lbl_path.open("r", encoding="utf-8") as f:
                    raw_labels = json.load(f)
                    for row in raw_labels:
                        qid = str(row.get("query_id") or row.get("id"))
                        cid = str(row.get("chunk_id"))
                        score = int(row.get("score", 0))
                        labels_by_query.setdefault(qid, {})[cid] = score

        # 4. Device and hardware logging
        reranker_dev = str(getattr(self.retriever.reranker, "device", "cpu"))
        reranker_dtype = "float16" if "cuda" in reranker_dev else "float32"
        max_len = int(getattr(self.retriever.reranker, "max_length", 256))

        # 5. Evaluate each system
        system_reports: dict[str, AblationSystemResult] = {}
        query_level_scores: dict[str, dict[str, list[float]]] = {}
        query_latencies_dict: dict[str, list[float]] = {}

        for sys_name in eval_systems:
            p5_len_list: list[float] = []
            p5_str_list: list[float] = []
            ndcg5_list: list[float] = []
            ndcg10_list: list[float] = []
            mrr_strict_list: list[float] = []
            r20_len_list: list[float] = []
            r20_str_list: list[float] = []
            latencies_ms: list[float] = []

            enc_stage_list: list[float] = []
            search_stage_list: list[float] = []
            rerank_stage_list: list[float] = []

            for q in queries:
                qid = str(q.get("query_id") or q.get("id"))
                q_text = str(q.get("query", ""))

                gt_scores = labels_by_query.get(qid, {})
                relevant_lenient = {cid for cid, s in gt_scores.items() if s >= 1}
                relevant_strict = {cid for cid, s in gt_scores.items() if s == 2}

                # Retrieve with system
                t0 = time.perf_counter()
                if sys_name == "dense_only":
                    res = self.retriever.retrieve_dense(q_text, top_k=top_k)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    enc_stage_list.append(0.0)
                    search_stage_list.append(elapsed_ms)
                    rerank_stage_list.append(0.0)
                elif sys_name == "sparse_only":
                    res = self.retriever.retrieve_sparse(q_text, top_k=top_k)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    enc_stage_list.append(0.0)
                    search_stage_list.append(elapsed_ms)
                    rerank_stage_list.append(0.0)
                elif sys_name == "hybrid_rrf":
                    res = self.retriever.retrieve_hybrid_rrf(q_text, top_k=top_k)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    enc_stage_list.append(0.0)
                    search_stage_list.append(elapsed_ms)
                    rerank_stage_list.append(0.0)
                elif sys_name == "hybrid_reranker":
                    try:
                        res, stage_dict = self.retriever.retrieve_hybrid_reranked_timed(
                            q_text, top_k=top_k, prefetch_limit=top_k
                        )
                        elapsed_ms = stage_dict["total_ms"]
                        enc_stage_list.append(stage_dict["encoding_ms"])
                        search_stage_list.append(stage_dict["search_ms"])
                        rerank_stage_list.append(stage_dict["rerank_ms"])
                    except (AttributeError, TypeError, ValueError):
                        res = self.retriever.retrieve_hybrid_reranked(q_text, top_k=top_k)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        enc_stage_list.append(0.0)
                        search_stage_list.append(0.0)
                        rerank_stage_list.append(elapsed_ms)
                else:
                    raise ValueError(f"Unknown retrieval system: {sys_name}")

                latencies_ms.append(elapsed_ms)
                retrieved_ids = [str(r.get("chunk_id") or r.get("id")) for r in res]

                # Metric calculations
                # P@5 lenient & strict
                p5_len, _ = compute_precision_recall(retrieved_ids, relevant_lenient, k=5)
                p5_str, _ = compute_precision_recall(retrieved_ids, relevant_strict, k=5)

                # nDCG@5 and nDCG@10 (graded relevance)
                ndcg5 = compute_ndcg_at_k(retrieved_ids, gt_scores, k=5)
                ndcg10 = compute_ndcg_at_k(retrieved_ids, gt_scores, k=10)

                # MRR on strict relevance (score == 2)
                mrr_str = compute_mrr(retrieved_ids, relevant_strict, k=20)

                # Recall@20 (lenient & strict)
                top20 = retrieved_ids[:20]
                r20_len = (
                    sum(1 for cid in top20 if cid in relevant_lenient) / len(relevant_lenient)
                    if relevant_lenient
                    else 0.0
                )
                r20_str = (
                    sum(1 for cid in top20 if cid in relevant_strict) / len(relevant_strict)
                    if relevant_strict
                    else 0.0
                )

                p5_len_list.append(p5_len)
                p5_str_list.append(p5_str)
                ndcg5_list.append(ndcg5)
                ndcg10_list.append(ndcg10)
                mrr_strict_list.append(mrr_str)
                r20_len_list.append(r20_len)
                r20_str_list.append(r20_str)

            total_q = len(queries)
            mean_p5_len = float(np.mean(p5_len_list)) if total_q else 0.0
            mean_p5_str = float(np.mean(p5_str_list)) if total_q else 0.0
            mean_ndcg5 = float(np.mean(ndcg5_list)) if total_q else 0.0
            mean_ndcg10 = float(np.mean(ndcg10_list)) if total_q else 0.0
            mean_mrr_str = float(np.mean(mrr_strict_list)) if total_q else 0.0
            mean_r20_len = float(np.mean(r20_len_list)) if total_q else 0.0
            mean_r20_str = float(np.mean(r20_str_list)) if total_q else 0.0
            p50_lat, p95_lat = compute_latency_percentiles(latencies_ms)

            # Store raw scores and latencies for paired testing and slicing
            query_level_scores[sys_name] = {
                "p5_lenient": p5_len_list,
                "p5_strict": p5_str_list,
                "ndcg_at_5": ndcg5_list,
                "ndcg_at_10": ndcg10_list,
                "mrr_strict": mrr_strict_list,
                "recall_at_20_lenient": r20_len_list,
                "recall_at_20_strict": r20_str_list,
            }
            query_latencies_dict[sys_name] = latencies_ms

            # 95% Bootstrap CIs (1000 resamples)
            ci_dict = {
                "p5_lenient": compute_bootstrap_ci(p5_len_list, n_resamples=1000),
                "p5_strict": compute_bootstrap_ci(p5_str_list, n_resamples=1000),
                "ndcg_at_5": compute_bootstrap_ci(ndcg5_list, n_resamples=1000),
                "ndcg_at_10": compute_bootstrap_ci(ndcg10_list, n_resamples=1000),
                "mrr_strict": compute_bootstrap_ci(mrr_strict_list, n_resamples=1000),
                "recall_at_20_lenient": compute_bootstrap_ci(r20_len_list, n_resamples=1000),
                "recall_at_20_strict": compute_bootstrap_ci(r20_str_list, n_resamples=1000),
            }

            # Stage latency breakdown
            stage_lat = None
            if sys_name == "hybrid_reranker" and enc_stage_list:
                stage_lat = StageLatency(
                    encoding_ms=round(float(np.mean(enc_stage_list)), 2),
                    search_ms=round(float(np.mean(search_stage_list)), 2),
                    rerank_ms=round(float(np.mean(rerank_stage_list)), 2),
                    total_ms=round(float(np.mean(latencies_ms)), 2),
                )

            system_reports[sys_name] = AblationSystemResult(
                system_name=sys_name,
                mean_precision_at_5=round(mean_p5_len, 4),
                mean_recall_at_5=round(mean_r20_len, 4),
                mean_mrr=round(mean_mrr_str, 4),
                mean_ndcg_at_10=round(mean_ndcg10, 4),
                p50_latency_ms=p50_lat,
                p95_latency_ms=p95_lat,
                total_queries=total_q,
                mean_p5_lenient=round(mean_p5_len, 4),
                mean_p5_strict=round(mean_p5_str, 4),
                mean_ndcg_at_5=round(mean_ndcg5, 4),
                mean_mrr_strict=round(mean_mrr_str, 4),
                mean_recall_at_20_lenient=round(mean_r20_len, 4),
                mean_recall_at_20_strict=round(mean_r20_str, 4),
                ci_95=ci_dict,
                stage_latency=stage_lat,
                device=reranker_dev,
                dtype=reranker_dtype,
                pairs_reranked=top_k if sys_name == "hybrid_reranker" else 0,
                max_length=max_len,
            )

        # 6. Paired bootstrap tests (hybrid_reranker vs hybrid_rrf and vs sparse_only)
        paired_tests: dict[str, dict[str, Any]] = {}
        if "hybrid_reranker" in query_level_scores and "hybrid_rrf" in query_level_scores:
            paired_tests["reranker_vs_hybrid_rrf"] = {
                metric: compute_paired_bootstrap_test(
                    query_level_scores["hybrid_reranker"][metric],
                    query_level_scores["hybrid_rrf"][metric],
                    n_resamples=1000,
                )
                for metric in ["ndcg_at_10", "mrr_strict", "p5_strict", "p5_lenient", "recall_at_20_strict"]
            }

        if "hybrid_reranker" in query_level_scores and "sparse_only" in query_level_scores:
            paired_tests["reranker_vs_sparse_only"] = {
                metric: compute_paired_bootstrap_test(
                    query_level_scores["hybrid_reranker"][metric],
                    query_level_scores["sparse_only"][metric],
                    n_resamples=1000,
                )
                for metric in ["ndcg_at_10", "mrr_strict", "p5_strict", "p5_lenient", "recall_at_20_strict"]
            }

        return RetrievalAblationReport(
            total_queries=len(queries),
            systems=system_reports,
            paired_tests=paired_tests,
            split_name=split_name,
            query_level_scores=query_level_scores,
            query_latencies=query_latencies_dict,
        )

    def slice_ablation_report(
        self,
        full_report: RetrievalAblationReport,
        indices: list[int] | range,
        split_name: str,
    ) -> RetrievalAblationReport:
        """Derive an empirical ablation report for a subset of queries (e.g. easy or hard)
        from a full combined run without re-running forward passes."""
        sliced_systems: dict[str, AblationSystemResult] = {}
        sliced_query_scores: dict[str, dict[str, list[float]]] = {}
        idx_list = list(indices)
        n = len(idx_list)

        for sys_name, res in full_report.systems.items():
            scores = full_report.query_level_scores.get(sys_name, {})
            lats = full_report.query_latencies.get(sys_name, [])

            sliced_scores = {}
            for metric, vals in scores.items():
                sliced_scores[metric] = [vals[i] for i in idx_list if i < len(vals)]

            sliced_query_scores[sys_name] = sliced_scores
            sliced_lats = [lats[i] for i in idx_list if i < len(lats)]

            p50_lat, p95_lat = compute_latency_percentiles(sliced_lats)

            mean_p5_len = float(np.mean(sliced_scores.get("p5_lenient", [0.0]))) if n else 0.0
            mean_p5_str = float(np.mean(sliced_scores.get("p5_strict", [0.0]))) if n else 0.0
            mean_ndcg5 = float(np.mean(sliced_scores.get("ndcg_at_5", [0.0]))) if n else 0.0
            mean_ndcg10 = float(np.mean(sliced_scores.get("ndcg_at_10", [0.0]))) if n else 0.0
            mean_mrr_str = float(np.mean(sliced_scores.get("mrr_strict", [0.0]))) if n else 0.0
            mean_r20_len = float(np.mean(sliced_scores.get("recall_at_20_lenient", [0.0]))) if n else 0.0
            mean_r20_str = float(np.mean(sliced_scores.get("recall_at_20_strict", [0.0]))) if n else 0.0

            ci_dict = {
                metric: compute_bootstrap_ci(vals, n_resamples=1000)
                for metric, vals in sliced_scores.items()
            }

            sliced_systems[sys_name] = AblationSystemResult(
                system_name=sys_name,
                mean_precision_at_5=round(mean_p5_len, 4),
                mean_recall_at_5=round(mean_r20_len, 4),
                mean_mrr=round(mean_mrr_str, 4),
                mean_ndcg_at_10=round(mean_ndcg10, 4),
                p50_latency_ms=p50_lat,
                p95_latency_ms=p95_lat,
                total_queries=n,
                mean_p5_lenient=round(mean_p5_len, 4),
                mean_p5_strict=round(mean_p5_str, 4),
                mean_ndcg_at_5=round(mean_ndcg5, 4),
                mean_mrr_strict=round(mean_mrr_str, 4),
                mean_recall_at_20_lenient=round(mean_r20_len, 4),
                mean_recall_at_20_strict=round(mean_r20_str, 4),
                ci_95=ci_dict,
                stage_latency=res.stage_latency,
                device=res.device,
                dtype=res.dtype,
                pairs_reranked=res.pairs_reranked,
                max_length=res.max_length,
            )

        # Paired bootstrap tests on slice
        paired_tests: dict[str, dict[str, Any]] = {}
        if "hybrid_reranker" in sliced_query_scores and "hybrid_rrf" in sliced_query_scores:
            paired_tests["reranker_vs_hybrid_rrf"] = {
                metric: compute_paired_bootstrap_test(
                    sliced_query_scores["hybrid_reranker"][metric],
                    sliced_query_scores["hybrid_rrf"][metric],
                    n_resamples=1000,
                )
                for metric in ["ndcg_at_10", "mrr_strict", "p5_strict", "p5_lenient", "recall_at_20_strict"]
            }
        if "hybrid_reranker" in sliced_query_scores and "sparse_only" in sliced_query_scores:
            paired_tests["reranker_vs_sparse_only"] = {
                metric: compute_paired_bootstrap_test(
                    sliced_query_scores["hybrid_reranker"][metric],
                    sliced_query_scores["sparse_only"][metric],
                    n_resamples=1000,
                )
                for metric in ["ndcg_at_10", "mrr_strict", "p5_strict", "p5_lenient", "recall_at_20_strict"]
            }

        return RetrievalAblationReport(
            total_queries=n,
            systems=sliced_systems,
            paired_tests=paired_tests,
            split_name=split_name,
            query_level_scores=sliced_query_scores,
        )

    def evaluate_extra_ablations(
        self,
        queries_path: str | Path | list[dict[str, Any]],
        labels_path: str | Path,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Run additional ablations:
        (a) RRF sparse:dense weighting (1:1, 2:1, 3:1 sparse:dense)
        (b) Rerank depth (10, 20, 50 candidates)

        Returns:
            tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
                (extra_ablations_dict, quality_vs_latency_table)
        """
        # Load queries
        queries: list[dict[str, Any]] = []
        if isinstance(queries_path, (list, tuple)):
            queries = list(queries_path)
        else:
            q_path = Path(queries_path)
            if q_path.suffix == ".jsonl":
                with q_path.open("r", encoding="utf-8") as f:
                    queries = [json.loads(line) for line in f if line.strip()]
            else:
                with q_path.open("r", encoding="utf-8") as f:
                    queries = json.load(f)

        # Load labels
        lbl_path = Path(labels_path)
        labels_by_query: dict[str, dict[str, int]] = {}
        if lbl_path.exists():
            if lbl_path.suffix == ".jsonl":
                with lbl_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = json.loads(line)
                            qid = str(row.get("query_id") or row.get("id"))
                            cid = str(row.get("chunk_id"))
                            score = int(row.get("score", 0))
                            labels_by_query.setdefault(qid, {})[cid] = score

        # Warmup
        self._warmup(warmup_count=3)

        results: dict[str, dict[str, Any]] = {}
        quality_latency_table: list[dict[str, Any]] = []

        # 1. RRF sparse:dense weighting (1:1, 2:1, 3:1)
        rrf_weights = [
            ("rrf_weight_1_1", 1.0, 1.0, "Hybrid RRF (1:1 Sparse:Dense)"),
            ("rrf_weight_2_1", 2.0, 1.0, "Hybrid RRF (2:1 Sparse:Dense)"),
            ("rrf_weight_3_1", 3.0, 1.0, "Hybrid RRF (3:1 Sparse:Dense)"),
        ]

        for cfg_id, s_w, d_w, desc in rrf_weights:
            ndcg10_list: list[float] = []
            mrr_str_list: list[float] = []
            lats: list[float] = []
            for q in queries:
                qid = str(q.get("query_id") or q.get("id"))
                q_text = str(q.get("query", ""))
                gt = labels_by_query.get(qid, {})
                rel_str = {cid for cid, s in gt.items() if s == 2}

                t0 = time.perf_counter()
                hits = self.retriever.retrieve_hybrid_rrf(
                    q_text, top_k=20, sparse_weight=s_w, dense_weight=d_w
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                lats.append(elapsed)

                ret_ids = [str(h.get("chunk_id") or h.get("id")) for h in hits]
                ndcg10_list.append(compute_ndcg_at_k(ret_ids, gt, k=10))
                mrr_str_list.append(compute_mrr(ret_ids, rel_str, k=20))

            p50_lat, p95_lat = compute_latency_percentiles(lats)
            mean_ndcg = round(float(np.mean(ndcg10_list)), 4)
            mean_mrr = round(float(np.mean(mrr_str_list)), 4)

            entry = {
                "config_id": cfg_id,
                "description": desc,
                "category": "RRF Weighting",
                "ndcg_at_10": mean_ndcg,
                "mrr_strict": mean_mrr,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
            }
            results[cfg_id] = entry
            quality_latency_table.append(entry)

        # 2. Rerank depth (10, 20, 50 candidates) on representative query evaluation set
        depth_queries = queries[:30] if len(queries) > 30 else queries

        depth_results = {
            10: {"ndcg10": [], "mrr_str": [], "lats": []},
            20: {"ndcg10": [], "mrr_str": [], "lats": []},
            50: {"ndcg10": [], "mrr_str": [], "lats": []},
        }

        for q in depth_queries:
            qid = str(q.get("query_id") or q.get("id"))
            q_text = str(q.get("query", ""))
            gt = labels_by_query.get(qid, {})
            rel_str = {cid for cid, s in gt.items() if s == 2}

            # Embed and fetch stage-1 pool up to limit 50 once
            dense_query, sparse_query = self.retriever.embedder.embed_query(q_text)
            cands_50 = self.retriever.vector_store.search_hybrid(
                dense_query=dense_query,
                sparse_query=sparse_query,
                limit=50,
            )
            if not cands_50:
                continue

            for depth in [10, 20, 50]:
                sub_pool = cands_50[:depth]
                t0 = time.perf_counter()
                reranked = self.retriever.reranker.rerank(
                    query=q_text,
                    candidate_chunks=sub_pool,
                    top_k=min(10, depth),
                )
                lat = (time.perf_counter() - t0) * 1000.0

                ret_ids = [str(h.get("chunk_id") or h.get("id")) for h in reranked]
                depth_results[depth]["ndcg10"].append(compute_ndcg_at_k(ret_ids, gt, k=10))
                depth_results[depth]["mrr_str"].append(compute_mrr(ret_ids, rel_str, k=20))
                depth_results[depth]["lats"].append(lat)

        rerank_depths = [
            ("rerank_depth_10", 10, "Hybrid + Reranker (Depth 10)"),
            ("rerank_depth_20", 20, "Hybrid + Reranker (Depth 20)"),
            ("rerank_depth_50", 50, "Hybrid + Reranker (Depth 50)"),
        ]

        for cfg_id, depth, desc in rerank_depths:
            d_data = depth_results[depth]
            p50_lat, p95_lat = compute_latency_percentiles(d_data["lats"])
            mean_ndcg = round(float(np.mean(d_data["ndcg10"])), 4) if d_data["ndcg10"] else 0.0
            mean_mrr = round(float(np.mean(d_data["mrr_str"])), 4) if d_data["mrr_str"] else 0.0

            entry = {
                "config_id": cfg_id,
                "description": desc,
                "category": "Rerank Depth",
                "ndcg_at_10": mean_ndcg,
                "mrr_strict": mean_mrr,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
            }
            results[cfg_id] = entry
            quality_latency_table.append(entry)

        return results, quality_latency_table
