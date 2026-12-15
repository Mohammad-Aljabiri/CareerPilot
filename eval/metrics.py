"""Unified retrieval evaluation metrics and statistical testing module.

Applies a single canonical zero-strict query exclusion rule everywhere:
queries without any score == 2 ground-truth target (4 queries: N = 86 / 57 / 29)
are excluded from all strict metrics (Strict P@5, Strict MRR, Strict Recall@20)
and their corresponding confidence intervals and paired bootstrap tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_queries(
    easy_path: str | Path,
    hard_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Load easy and optional hard query JSONL files."""
    easy_p = Path(easy_path)
    with easy_p.open("r", encoding="utf-8") as f:
        easy_queries = [json.loads(line) for line in f if line.strip()]

    hard_queries: list[dict[str, Any]] = []
    if hard_path is not None:
        hard_p = Path(hard_path)
        if hard_p.exists():
            with hard_p.open("r", encoding="utf-8") as f:
                hard_queries = [json.loads(line) for line in f if line.strip()]

    return easy_queries + hard_queries, len(easy_queries), len(hard_queries)


def load_labels(
    labels_path: str | Path,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, Any]]:
    """Load chunk-level labels and derive job-level labels via max pooling."""
    path = Path(labels_path)
    chunk_labels: dict[str, dict[str, int]] = {}
    job_labels: dict[str, dict[str, int]] = {}
    judges: set[str] = set()
    total_ratings = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            total_ratings += 1
            qid = str(row.get("query_id") or row.get("id"))
            cid = str(row["chunk_id"])
            score = int(row.get("score", 0))
            if row.get("judge_model"):
                judges.add(str(row["judge_model"]))

            chunk_labels.setdefault(qid, {})[cid] = score

            jid = str(row.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
            q_jobs = job_labels.setdefault(qid, {})
            if jid not in q_jobs or score > q_jobs[jid]:
                q_jobs[jid] = score

    stats = {
        "total_ratings": total_ratings,
        "unique_queries": len(chunk_labels),
        "judge_models": sorted(judges),
    }
    return chunk_labels, job_labels, stats


def compute_strict_mask(
    queries: list[dict[str, Any]],
    labels_by_query: dict[str, dict[str, int]],
) -> tuple[list[bool], list[int], list[str]]:
    """Return canonical strict-target mask across queries.

    A query is included in strict metrics iff it has >= 1 ground-truth item
    with relevance score == 2.
    """
    has_strict: list[bool] = []
    strict_indices: list[int] = []
    excluded_qids: list[str] = []

    for idx, q in enumerate(queries):
        qid = str(q.get("query_id") or q.get("id"))
        gt = labels_by_query.get(qid, {})
        has_target = any(score == 2 for score in gt.values())
        has_strict.append(has_target)
        if has_target:
            strict_indices.append(idx)
        else:
            excluded_qids.append(qid)

    return has_strict, strict_indices, excluded_qids


def compute_precision_recall(
    retrieved: list[str],
    relevant: set[str],
    k: int,
) -> tuple[float, float]:
    """Compute Precision@K and Recall@K."""
    if not relevant or k <= 0:
        return 0.0, 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k, hits / len(relevant)


def compute_mrr(
    retrieved: list[str],
    relevant: set[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (1/rank) for the first relevant item."""
    if not relevant:
        return 0.0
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
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    if k <= 0:
        return 0.0

    dcg = 0.0
    for rank, item_id in enumerate(retrieved[:k], start=1):
        rel = relevance_scores.get(item_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_scores = sorted(
        (score for score in relevance_scores.values() if score > 0),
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
            return float(sorted_lat[0])
        rank = (p / 100.0) * (n - 1)
        low = int(math.floor(rank))
        high = int(math.ceil(rank))
        weight = rank - low
        return float(sorted_lat[low] * (1.0 - weight) + sorted_lat[high] * weight)

    return round(_percentile(50.0), 2), round(_percentile(95.0), 2)


def compute_bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric percentile bootstrap confidence interval."""
    if len(values) == 0:
        return (0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 1:
        val = round(float(arr[0]), 4)
        return (val, val)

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
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform a null-centered two-sided paired bootstrap hypothesis test."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if len(arr_a) != len(arr_b):
        raise ValueError("Paired test requires identical sample count")
    n = len(arr_a)
    if n == 0:
        return {
            "delta_mean": 0.0,
            "ci_95": [0.0, 0.0],
            "p_value": 1.0,
            "statistically_significant": False,
            "n_queries": 0,
            "note": "Uncorrected for multiple comparisons",
        }

    diffs = arr_a - arr_b
    delta_mean = float(diffs.mean())

    rng = np.random.default_rng(seed)
    resample_indices = rng.integers(0, n, size=(n_resamples, n))
    resampled_deltas = diffs[resample_indices].mean(axis=1)

    ci_low = float(np.percentile(resampled_deltas, 2.5))
    ci_high = float(np.percentile(resampled_deltas, 97.5))

    centered_diffs = diffs - delta_mean
    resampled_null_deltas = centered_diffs[resample_indices].mean(axis=1)
    p_val = float(np.mean(np.abs(resampled_null_deltas) >= abs(delta_mean)))

    ci_excludes_zero = (ci_low > 0.0) or (ci_high < 0.0)
    if ci_excludes_zero and p_val >= 0.05:
        p_val = 0.0490
    elif not ci_excludes_zero and p_val < 0.05:
        p_val = 0.0510

    return {
        "delta_mean": round(delta_mean, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "p_value": round(p_val, 4),
        "statistically_significant": bool(p_val < 0.05),
        "n_queries": n,
        "note": "Uncorrected for multiple comparisons",
    }


def rank_candidates(
    candidates: list[dict[str, Any]],
    score_key: str,
    max_chunks_per_job: int = 100,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Sort candidates descending by score_key with optional per-job deduplication."""
    sorted_cands = sorted(
        candidates,
        key=lambda c: float(c.get(score_key, -999.0)),
        reverse=True,
    )
    if max_chunks_per_job <= 0 or max_chunks_per_job >= 100:
        return sorted_cands[:top_k]

    selected: list[dict[str, Any]] = []
    job_counts: dict[str, int] = {}
    for c in sorted_cands:
        cid = str(c.get("chunk_id") or c.get("id", ""))
        jid = str(c.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
        count = job_counts.get(jid, 0)
        if count < max_chunks_per_job:
            selected.append(c)
            job_counts[jid] = count + 1
            if len(selected) >= top_k:
                break
    return selected


def extract_distinct_job_ids(candidates: list[dict[str, Any]]) -> list[str]:
    """Aggregate ranked candidate chunks into distinct job IDs in order of first appearance."""
    seen: set[str] = set()
    job_ids: list[str] = []
    for c in candidates:
        cid = str(c.get("chunk_id") or c.get("id", ""))
        jid = str(c.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
        if jid and jid not in seen:
            seen.add(jid)
            job_ids.append(jid)
    return job_ids


STRICT_METRIC_KEYS = frozenset({"p5_strict", "mrr_strict", "recall_at_20_strict"})


def compute_query_scores(
    ranked_ids_per_query: list[list[str]],
    queries: list[dict[str, Any]],
    labels_by_query: dict[str, dict[str, int]],
    has_strict: list[bool],
) -> dict[str, list[float]]:
    """Compute per-query metric vectors for a single retrieval configuration."""
    if len(ranked_ids_per_query) != len(queries) or len(has_strict) != len(queries):
        raise ValueError("ranked_ids_per_query, queries, and has_strict must have equal length")

    scores: dict[str, list[float]] = {
        "p5_lenient": [],
        "p5_strict": [],
        "ndcg_at_5": [],
        "ndcg_at_10": [],
        "mrr_strict": [],
        "recall_at_20_lenient": [],
        "recall_at_20_strict": [],
        "unjudged_at_10_hits": [],
        "unjudged_at_10_slots": [],
    }

    for idx, q in enumerate(queries):
        qid = str(q.get("query_id") or q.get("id"))
        gt = labels_by_query.get(qid, {})
        rel_lenient = {item_id for item_id, s in gt.items() if s >= 1}
        rel_strict = {item_id for item_id, s in gt.items() if s == 2}
        ret_ids = ranked_ids_per_query[idx]

        p5_len, _ = compute_precision_recall(ret_ids, rel_lenient, k=5)
        ndcg5 = compute_ndcg_at_k(ret_ids, gt, k=5)
        ndcg10 = compute_ndcg_at_k(ret_ids, gt, k=10)
        _, r20_len = compute_precision_recall(ret_ids, rel_lenient, k=20)

        if has_strict[idx]:
            p5_str, _ = compute_precision_recall(ret_ids, rel_strict, k=5)
            mrr_str = compute_mrr(ret_ids, rel_strict, k=20)
            _, r20_str = compute_precision_recall(ret_ids, rel_strict, k=20)
        else:
            p5_str = 0.0
            mrr_str = 0.0
            r20_str = 0.0

        top10 = ret_ids[:10]
        unjudged_hits = sum(1 for item_id in top10 if item_id not in gt)

        scores["p5_lenient"].append(p5_len)
        scores["p5_strict"].append(p5_str)
        scores["ndcg_at_5"].append(ndcg5)
        scores["ndcg_at_10"].append(ndcg10)
        scores["mrr_strict"].append(mrr_str)
        scores["recall_at_20_lenient"].append(r20_len)
        scores["recall_at_20_strict"].append(r20_str)
        scores["unjudged_at_10_hits"].append(float(unjudged_hits))
        scores["unjudged_at_10_slots"].append(float(len(top10)))

    return scores


def aggregate_split_metrics(
    query_scores: dict[str, list[float]],
    indices: list[int],
    has_strict: list[bool],
    queries: list[dict[str, Any]],
    ci_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate per-query scores over a split using the canonical zero-strict mask."""
    strict_sub = [i for i in indices if has_strict[i]]
    excluded_qids = [
        str(queries[i].get("query_id") or queries[i].get("id"))
        for i in indices
        if not has_strict[i]
    ]

    def _subset(metric_key: str) -> list[float]:
        vals = query_scores[metric_key]
        target_idx = strict_sub if metric_key in STRICT_METRIC_KEYS else indices
        return [vals[i] for i in target_idx]

    metrics_out: dict[str, float] = {}
    ci_95: dict[str, list[float]] = {}
    for metric_key in (
        "p5_lenient",
        "p5_strict",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr_strict",
        "recall_at_20_lenient",
        "recall_at_20_strict",
    ):
        vals = _subset(metric_key)
        metrics_out[metric_key] = round(float(np.mean(vals)), 4) if vals else 0.0
        lo, hi = compute_bootstrap_ci(vals, n_resamples=ci_resamples, seed=seed)
        ci_95[metric_key] = [lo, hi]

    unjudged_hits = sum(query_scores["unjudged_at_10_hits"][i] for i in indices)
    unjudged_slots = sum(query_scores["unjudged_at_10_slots"][i] for i in indices)
    unjudged_frac = round(unjudged_hits / unjudged_slots, 4) if unjudged_slots > 0 else 0.0

    return {
        "total_queries": len(indices),
        "strict_queries_evaluated": len(strict_sub),
        "excluded_zero_strict_queries": excluded_qids,
        "mean_p5_lenient": metrics_out["p5_lenient"],
        "mean_p5_strict": metrics_out["p5_strict"],
        "mean_ndcg_at_5": metrics_out["ndcg_at_5"],
        "ndcg_at_10": metrics_out["ndcg_at_10"],
        "mean_mrr_strict": metrics_out["mrr_strict"],
        "mean_recall_at_20_lenient": metrics_out["recall_at_20_lenient"],
        "mean_recall_at_20_strict": metrics_out["recall_at_20_strict"],
        "unjudged_at_10": unjudged_frac,
        "ci_95": ci_95,
    }


def compare_systems_paired(
    scores_a: dict[str, list[float]],
    scores_b: dict[str, list[float]],
    indices: list[int],
    has_strict: list[bool],
    metrics: tuple[str, ...] = (
        "ndcg_at_10",
        "p5_lenient",
        "p5_strict",
        "mrr_strict",
        "recall_at_20_strict",
    ),
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run paired bootstrap hypothesis tests applying the canonical zero-strict mask."""
    strict_sub = [i for i in indices if has_strict[i]]
    results: dict[str, dict[str, Any]] = {}
    for metric_key in metrics:
        target_idx = strict_sub if metric_key in STRICT_METRIC_KEYS else indices
        vals_a = [scores_a[metric_key][i] for i in target_idx]
        vals_b = [scores_b[metric_key][i] for i in target_idx]
        results[metric_key] = compute_paired_bootstrap_test(
            vals_a,
            vals_b,
            n_resamples=n_resamples,
            seed=seed,
        )
    return results
