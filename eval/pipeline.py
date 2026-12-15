"""Staged evaluation pipeline for CareerPilot retrieval benchmarking."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from careerpilot.config import get_settings
from careerpilot.reranker import build_candidate_passage
from careerpilot.retriever import CareerPilotRetriever, point_to_dict
from eval.metrics import (
    aggregate_split_metrics,
    compare_systems_paired,
    compute_latency_percentiles,
    compute_query_scores,
    compute_strict_mask,
    extract_distinct_job_ids,
    load_labels,
    load_queries,
    rank_candidates,
)

logger = logging.getLogger("eval.pipeline")

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"
CACHE_DIR = EVAL_DIR / "cache"

QUERIES_EASY_PATH = DATA_DIR / "queries.jsonl"
QUERIES_HARD_PATH = DATA_DIR / "queries_hard.jsonl"
LABELS_PATH = DATA_DIR / "labels_extended.jsonl"
JUDGE_AGREEMENT_PATH = DATA_DIR / "judge_agreement_300.json"

CANDIDATES_CACHE_PATH = CACHE_DIR / "candidates.json"
LATENCIES_CACHE_PATH = CACHE_DIR / "latencies.json"
CV_BENCHMARK_CACHE_PATH = CACHE_DIR / "cv_benchmark.json"
RESULTS_JSON_PATH = EVAL_DIR / "results.json"
RESULTS_MD_PATH = EVAL_DIR / "results.md"

WARMUP_QUERIES = [
    "senior backend engineer distributed systems python",
    "machine learning engineer pytorch model deployment",
    "devops cloud architect kubernetes terraform aws",
]


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _summarize_timings(records: list[dict[str, float]]) -> dict[str, Any]:
    totals = [r["total_ms"] for r in records]
    p50, p95 = compute_latency_percentiles(totals)
    mean_total = round(float(np.mean(totals)), 2) if totals else 0.0
    summary: dict[str, Any] = {
        "total_queries": len(records),
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "mean_latency_ms": mean_total,
    }
    if records and "encoding_ms" in records[0]:
        summary["stage_latency"] = {
            "encoding_ms": round(float(np.mean([r["encoding_ms"] for r in records])), 2),
            "search_ms": round(float(np.mean([r["search_ms"] for r in records])), 2),
            "rerank_ms": round(float(np.mean([r["rerank_ms"] for r in records])), 2),
            "total_ms": mean_total,
        }
    return summary


def stage_collect_candidates(
    candidates_path: Path = CANDIDATES_CACHE_PATH,
) -> dict[str, Any]:
    """Stage 1: Retrieve candidates from Qdrant and score with BGE-Reranker-v2-m3."""
    queries, easy_count, hard_count = load_queries(QUERIES_EASY_PATH, QUERIES_HARD_PATH)
    settings = get_settings()
    retriever = CareerPilotRetriever()
    total_points = retriever.vector_store.count()

    logger.info(
        "Stage 1 (collect): %d queries (%d easy, %d hard) against %s (%d points)",
        len(queries),
        easy_count,
        hard_count,
        settings.qdrant_url or settings.qdrant_path,
        total_points,
    )

    for wq in WARMUP_QUERIES:
        retriever.retrieve(wq)

    query_entries: list[dict[str, Any]] = []
    rerank_pairs: list[list[str]] = []
    rerank_refs: list[tuple[int, str, int]] = []

    for q_idx, q in enumerate(queries):
        qid = str(q.get("query_id") or q.get("id"))
        q_text = str(q["query"])

        # Live production pipeline (job-level dedup max_chunks_per_job=1, top_k=10)
        resp_default = retriever.retrieve(q_text, top_k=10)
        shipped_cands = [c.model_dump() for c in resp_default.citations]
        rrf_dedup_cands = retriever.retrieve_hybrid_rrf_unweighted(
            q_text, top_k=10, max_chunks_per_job=1
        )

        # Stage-1 pools without job dedup
        dense_q, sparse_q = retriever.embedder.embed_query(q_text)
        dense_20 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_dense(dense_q, limit=20)
        ]
        sparse_20 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_sparse(sparse_q, limit=20)
        ]
        hybrid_50 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_hybrid(dense_q, sparse_q, limit=50)
        ]
        rrf_2_1_20 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_hybrid(
                dense_q, sparse_q, limit=20, sparse_weight=2.0, dense_weight=1.0
            )
        ]
        rrf_3_1_20 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_hybrid(
                dense_q, sparse_q, limit=20, sparse_weight=3.0, dense_weight=1.0
            )
        ]
        rrf_3_1_50 = [
            point_to_dict(p)
            for p in retriever.vector_store.search_hybrid(
                dense_q,
                sparse_q,
                limit=50,
                sparse_weight=retriever.default_sparse_weight,
                dense_weight=retriever.default_dense_weight,
            )
        ]

        entry = {
            "query_id": qid,
            "query": q_text,
            "split": "easy" if q_idx < easy_count else "hard",
            "shipped_default": shipped_cands,
            "hybrid_rrf_dedup": rrf_dedup_cands,
            "dense_20": dense_20,
            "sparse_20": sparse_20,
            "hybrid_50": hybrid_50,
            "rrf_2_1_20": rrf_2_1_20,
            "rrf_3_1_20": rrf_3_1_20,
            "rrf_3_1_50": rrf_3_1_50,
        }
        query_entries.append(entry)

        for pool_name, limit in (
            ("rrf_3_1_50", 50),
            ("hybrid_50", 50),
            ("dense_20", 15),
            ("sparse_20", 15),
        ):
            for c_idx, cand in enumerate(entry[pool_name][:limit]):
                rerank_pairs.append([q_text, build_candidate_passage(cand)])
                rerank_refs.append((q_idx, pool_name, c_idx))

        if (q_idx + 1) % 15 == 0:
            logger.info("Collected candidates for [%d/%d] queries", q_idx + 1, len(queries))

    active_max_length = int(retriever.reranker.max_length)
    logger.info(
        "Scoring %d pairs with BGE-Reranker-v2-m3 (%s, max_length=%d)...",
        len(rerank_pairs),
        retriever.reranker.dtype,
        active_max_length,
    )
    t0 = time.perf_counter()
    scores = retriever.reranker.compute_scores(rerank_pairs, batch_size=32, max_length=active_max_length)
    score_time_s = time.perf_counter() - t0

    for score_val, (q_idx, pool_name, c_idx) in zip(scores, rerank_refs):
        query_entries[q_idx][pool_name][c_idx]["rerank_score"] = float(score_val)

    payload = {
        "metadata": {
            "collected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "qdrant_mode": "server" if settings.qdrant_url else "embedded",
            "qdrant_target": settings.qdrant_url or str(settings.qdrant_path),
            "collection_name": settings.collection_name,
            "indexed_chunks": total_points,
            "total_queries": len(queries),
            "easy_count": easy_count,
            "hard_count": hard_count,
            "rrf_sparse_weight": float(retriever.default_sparse_weight),
            "rrf_dense_weight": float(retriever.default_dense_weight),
            "reranker_device": str(retriever.reranker.device),
            "reranker_dtype": str(retriever.reranker.dtype),
            "reranker_max_length": active_max_length,
            "prefetch_limit": int(retriever.default_prefetch_limit),
            "max_chunks_per_job": int(retriever.default_max_chunks_per_job),
            "top_k": int(retriever.default_top_k),
            "pairs_scored": len(rerank_pairs),
            "score_time_s": round(score_time_s, 2),
        },
        "queries": query_entries,
    }

    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    with candidates_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    logger.info("Saved candidates cache to %s", candidates_path)
    return payload


def stage_measure_latencies(
    latencies_path: Path = LATENCIES_CACHE_PATH,
) -> dict[str, Any]:
    """Stage 2: Measure end-to-end and per-stage latencies across all 90 queries."""
    queries, _, _ = load_queries(QUERIES_EASY_PATH, QUERIES_HARD_PATH)
    retriever = CareerPilotRetriever()

    logger.info("Stage 2 (latency): warming up with %d queries...", len(WARMUP_QUERIES))
    for wq in WARMUP_QUERIES:
        retriever.retrieve(wq)

    timings: dict[str, list[dict[str, float]]] = {
        "dense_only": [],
        "sparse_only": [],
        "hybrid_rrf": [],
        "hybrid_rrf_dedup": [],
        "shipped_default": [],
        "rrf_weight_1_1": [],
        "rrf_weight_2_1": [],
        "rrf_weight_3_1": [],
        "depth_10": [],
        "depth_15": [],
        "depth_20": [],
        "depth_50": [],
    }

    for idx, q in enumerate(queries, start=1):
        q_text = str(q["query"])

        # First-stage methods (no dedup, top_k=20)
        t0 = time.perf_counter()
        retriever.retrieve_dense(q_text, top_k=20)
        timings["dense_only"].append({"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        t0 = time.perf_counter()
        retriever.retrieve_sparse(q_text, top_k=20)
        timings["sparse_only"].append({"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        t0 = time.perf_counter()
        retriever.retrieve_hybrid_rrf_unweighted(q_text, top_k=20, max_chunks_per_job=100)
        rrf_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        timings["hybrid_rrf"].append({"total_ms": rrf_ms})
        timings["rrf_weight_1_1"].append({"total_ms": rrf_ms})

        t0 = time.perf_counter()
        retriever.retrieve_hybrid_rrf_unweighted(q_text, top_k=10, max_chunks_per_job=1)
        timings["hybrid_rrf_dedup"].append({"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        t0 = time.perf_counter()
        retriever.retrieve_hybrid_rrf(
            q_text, top_k=20, max_chunks_per_job=100, sparse_weight=2.0, dense_weight=1.0
        )
        timings["rrf_weight_2_1"].append({"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        t0 = time.perf_counter()
        retriever.retrieve_hybrid_rrf(
            q_text, top_k=20, max_chunks_per_job=100, sparse_weight=3.0, dense_weight=1.0
        )
        timings["rrf_weight_3_1"].append({"total_ms": round((time.perf_counter() - t0) * 1000.0, 2)})

        # Shipped production default (3:1 RRF, prefetch=15, top_k=5, max_chunks_per_job=1, max_length=384)
        t0 = time.perf_counter()
        resp = retriever.retrieve(q_text)
        total_ms = (time.perf_counter() - t0) * 1000.0
        sl = resp.stage_latency or {}
        timings["shipped_default"].append({
            "encoding_ms": round(float(sl.get("encoding_ms", 0.0)), 2),
            "search_ms": round(float(sl.get("search_ms", 0.0)), 2),
            "rerank_ms": round(float(sl.get("rerank_ms", 0.0)), 2),
            "total_ms": round(total_ms, 2),
        })

        # Depth latencies (10, 15, 20, 50) sharing single encoding + depth-50 production weighted search
        t_enc0 = time.perf_counter()
        dense_q, sparse_q = retriever.embedder.embed_query(q_text)
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_s0 = time.perf_counter()
        hits_50 = retriever.vector_store.search_hybrid(
            dense_q,
            sparse_q,
            limit=50,
            sparse_weight=retriever.default_sparse_weight,
            dense_weight=retriever.default_dense_weight,
        )
        search_ms = (time.perf_counter() - t_s0) * 1000.0
        cands_50 = [point_to_dict(h) for h in hits_50]

        for depth in (10, 15, 20, 50):
            t_r0 = time.perf_counter()
            retriever.reranker.rerank(
                q_text, cands_50[:depth], top_k=min(20, depth), max_chunks_per_job=100
            )
            rerank_ms = (time.perf_counter() - t_r0) * 1000.0
            timings[f"depth_{depth}"].append({
                "encoding_ms": round(enc_ms, 2),
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(enc_ms + search_ms + rerank_ms, 2),
            })

        if idx % 15 == 0:
            logger.info("Measured latencies for [%d/%d] queries", idx, len(queries))

    payload = {
        "metadata": {
            "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "rrf_sparse_weight": float(retriever.default_sparse_weight),
            "rrf_dense_weight": float(retriever.default_dense_weight),
            "device": str(retriever.reranker.device),
            "dtype": str(retriever.reranker.dtype),
            "max_length": int(retriever.reranker.max_length),
            "warmup_queries": len(WARMUP_QUERIES),
            "total_queries": len(queries),
        },
        "systems": {k: _summarize_timings(v) for k, v in timings.items()},
        "raw_timings": timings,
    }

    latencies_path.parent.mkdir(parents=True, exist_ok=True)
    with latencies_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved latencies cache to %s", latencies_path)
    return payload


def _short_dtype(dtype_str: str) -> str:
    lowered = dtype_str.lower()
    if "float16" in lowered or "fp16" in lowered:
        return "FP16"
    if "bfloat16" in lowered or "bf16" in lowered:
        return "BF16"
    return "FP32"


def stage_compute_metrics(
    candidates_path: Path = CANDIDATES_CACHE_PATH,
    latencies_path: Path = LATENCIES_CACHE_PATH,
    results_json_path: Path = RESULTS_JSON_PATH,
    cv_benchmark_path: Path | None = None,
) -> dict[str, Any]:
    """Stage 3: Compute all retrieval metrics deterministically from cached candidates & latencies."""
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing candidates cache: {candidates_path}. Run 'collect' stage first.")
    if not latencies_path.exists():
        raise FileNotFoundError(f"Missing latencies cache: {latencies_path}. Run 'latency' stage first.")

    with candidates_path.open("r", encoding="utf-8") as f:
        cand_data = json.load(f)
    with latencies_path.open("r", encoding="utf-8") as f:
        lat_data = json.load(f)

    queries, easy_count, hard_count = load_queries(QUERIES_EASY_PATH, QUERIES_HARD_PATH)
    chunk_labels, job_labels, label_stats = load_labels(LABELS_PATH)
    has_strict_chunk, strict_idx_chunk, excluded_chunk = compute_strict_mask(queries, chunk_labels)
    has_strict_job, _strict_idx_job, excluded_job = compute_strict_mask(queries, job_labels)

    if excluded_chunk != excluded_job:
        raise RuntimeError(
            f"Strict exclusion mismatch between chunk ({excluded_chunk}) and job ({excluded_job})"
        )

    judge_agreement: dict[str, Any] = {}
    if JUDGE_AGREEMENT_PATH.exists():
        with JUDGE_AGREEMENT_PATH.open("r", encoding="utf-8") as f:
            ja = json.load(f)
        judge_agreement = {
            "sample_size": ja.get("sample_size", 0),
            "seed": ja.get("seed", 42),
            "original_judge": ja.get("original_judge"),
            "extended_judge": ja.get("extended_judge"),
            "exact_agreement_pct": ja.get("exact_agreement_pct"),
            "quadratic_weighted_kappa": ja.get("quadratic_weighted_kappa"),
            "linear_weighted_kappa": ja.get("linear_weighted_kappa"),
            "unweighted_kappa": ja.get("unweighted_kappa"),
            "kappa_threshold_met": ja.get("kappa_threshold_met"),
        }

    q_entries = cand_data["queries"]
    total_q = len(q_entries)
    splits_indices = {
        "combined": list(range(total_q)),
        "easy": list(range(easy_count)),
        "hard": list(range(easy_count, total_q)),
    }

    lat_systems = lat_data["systems"]
    cand_meta = cand_data["metadata"]
    rrf_sparse_weight = float(cand_meta.get("rrf_sparse_weight", 3.0))
    rrf_dense_weight = float(cand_meta.get("rrf_dense_weight", 1.0))
    rerank_max_len = int(cand_meta["reranker_max_length"])
    rerank_dtype = str(cand_meta["reranker_dtype"])
    rerank_device = str(cand_meta["reranker_device"])
    short_dtype = _short_dtype(rerank_dtype)

    sample_q = q_entries[0] if q_entries else {}
    prod_pool_key = "rrf_3_1_50" if "rrf_3_1_50" in sample_q else "hybrid_50"
    score_key = (
        "rerank_score"
        if sample_q.get(prod_pool_key) and "rerank_score" in sample_q[prod_pool_key][0]
        else "rerank_score_len192"
    )

    def _chunk_ids(cands: list[dict[str, Any]]) -> list[str]:
        return [str(c.get("chunk_id") or c.get("id")) for c in cands]

    # 1. Primary Live Pipeline (Job-level + Chunk-level, top_k=10, max_chunks_per_job=1)
    # Compares updated production pipeline (3:1 Sparse:Dense RRF + BGEReranker) against 1:1 Hybrid RRF baseline
    live_ranked_jobs = {
        "shipped_default": [extract_distinct_job_ids(q["shipped_default"]) for q in q_entries],
        "hybrid_rrf": [extract_distinct_job_ids(q["hybrid_rrf_dedup"]) for q in q_entries],
    }
    live_ranked_chunks = {
        "shipped_default": [_chunk_ids(q["shipped_default"]) for q in q_entries],
        "hybrid_rrf": [_chunk_ids(q["hybrid_rrf_dedup"]) for q in q_entries],
    }
    live_job_scores = {
        sys_k: compute_query_scores(ids, queries, job_labels, has_strict_job)
        for sys_k, ids in live_ranked_jobs.items()
    }
    live_chunk_scores = {
        sys_k: compute_query_scores(ids, queries, chunk_labels, has_strict_chunk)
        for sys_k, ids in live_ranked_chunks.items()
    }

    live_splits: dict[str, Any] = {}
    for split_name, indices in splits_indices.items():
        live_splits[split_name] = {
            "total_queries": len(indices),
            "strict_queries": sum(1 for i in indices if has_strict_job[i]),
            "shipped_default": {
                "job_level": aggregate_split_metrics(
                    live_job_scores["shipped_default"], indices, has_strict_job, queries, ci_resamples=10000
                ),
                "chunk_level": aggregate_split_metrics(
                    live_chunk_scores["shipped_default"], indices, has_strict_chunk, queries, ci_resamples=10000
                ),
            },
            "hybrid_rrf": {
                "job_level": aggregate_split_metrics(
                    live_job_scores["hybrid_rrf"], indices, has_strict_job, queries, ci_resamples=10000
                ),
                "chunk_level": aggregate_split_metrics(
                    live_chunk_scores["hybrid_rrf"], indices, has_strict_chunk, queries, ci_resamples=10000
                ),
            },
            "paired_bootstrap_test": {
                "job_level": compare_systems_paired(
                    live_job_scores["shipped_default"],
                    live_job_scores["hybrid_rrf"],
                    indices,
                    has_strict_job,
                    metrics=("ndcg_at_10", "p5_strict", "p5_lenient", "mrr_strict"),
                ),
                "chunk_level": compare_systems_paired(
                    live_chunk_scores["shipped_default"],
                    live_chunk_scores["hybrid_rrf"],
                    indices,
                    has_strict_chunk,
                    metrics=("ndcg_at_10", "p5_strict", "p5_lenient", "mrr_strict"),
                ),
            },
        }

    # 2. Secondary Chunk-Level 4-System Ablation
    ablation_ranked = {
        "dense_only": [_chunk_ids(q["dense_20"]) for q in q_entries],
        "sparse_only": [_chunk_ids(q["sparse_20"]) for q in q_entries],
        "hybrid_rrf": [_chunk_ids(q["hybrid_50"][:20]) for q in q_entries],
        "hybrid_reranker": [
            _chunk_ids(
                rank_candidates(
                    q[prod_pool_key][:15],
                    score_key,
                    max_chunks_per_job=100,
                    top_k=15,
                )
            )
            for q in q_entries
        ],
    }
    ablation_scores = {
        sys_k: compute_query_scores(ids, queries, chunk_labels, has_strict_chunk)
        for sys_k, ids in ablation_ranked.items()
    }

    system_lat_keys = {
        "dense_only": "dense_only",
        "sparse_only": "sparse_only",
        "hybrid_rrf": "hybrid_rrf",
        "hybrid_reranker": "shipped_default",
    }
    comparison_pairs = [
        ("reranker_vs_hybrid_rrf", "hybrid_reranker", "hybrid_rrf"),
        ("reranker_vs_sparse_only", "hybrid_reranker", "sparse_only"),
        ("hybrid_rrf_vs_sparse_only", "hybrid_rrf", "sparse_only"),
        ("hybrid_rrf_vs_dense_only", "hybrid_rrf", "dense_only"),
    ]

    splits_out: dict[str, Any] = {}
    for split_name, indices in splits_indices.items():
        rows: list[dict[str, Any]] = []
        for sys_k in ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranker"):
            agg = aggregate_split_metrics(
                ablation_scores[sys_k], indices, has_strict_chunk, queries, ci_resamples=1000
            )
            lat_info = lat_systems[system_lat_keys[sys_k]]
            row = {
                "system_name": sys_k,
                "total_queries": agg["total_queries"],
                "strict_queries_evaluated": agg["strict_queries_evaluated"],
                "excluded_zero_strict_queries": agg["excluded_zero_strict_queries"],
                "mean_p5_lenient": agg["mean_p5_lenient"],
                "mean_p5_strict": agg["mean_p5_strict"],
                "mean_ndcg_at_5": agg["mean_ndcg_at_5"],
                "ndcg_at_10": agg["ndcg_at_10"],
                "mean_mrr_strict": agg["mean_mrr_strict"],
                "mean_recall_at_20_lenient": agg["mean_recall_at_20_lenient"],
                "mean_recall_at_20_strict": agg["mean_recall_at_20_strict"],
                "unjudged_at_10": agg["unjudged_at_10"],
                "ci_95": agg["ci_95"],
                "p50_latency_ms": lat_info["p50_latency_ms"],
                "p95_latency_ms": lat_info["p95_latency_ms"],
                "stage_latency": lat_info.get("stage_latency") if sys_k == "hybrid_reranker" else None,
                "device": cand_meta["reranker_device"],
                "dtype": cand_meta["reranker_dtype"],
                "pairs_reranked": cand_meta["prefetch_limit"] if sys_k == "hybrid_reranker" else 0,
                "max_length": cand_meta["reranker_max_length"],
            }
            rows.append(row)

        paired = {
            comp_name: compare_systems_paired(
                ablation_scores[sys_a], ablation_scores[sys_b], indices, has_strict_chunk
            )
            for comp_name, sys_a, sys_b in comparison_pairs
        }
        splits_out[split_name] = {
            "split_name": split_name,
            "total_queries": len(indices),
            "strict_queries_evaluated": sum(1 for i in indices if has_strict_chunk[i]),
            "ablation_table": rows,
            "paired_tests": paired,
        }

    # 3. Extra Ablations (RRF weighting, Rerank depth, First-stage) — ALL using canonical zero-strict mask & measured latencies
    quality_latency_table: list[dict[str, Any]] = []

    rrf_pools = {
        "rrf_weight_1_1": ("Hybrid RRF (1:1 Sparse:Dense)", [_chunk_ids(q["hybrid_50"][:20]) for q in q_entries]),
        "rrf_weight_2_1": ("Hybrid RRF (2:1 Sparse:Dense)", [_chunk_ids(q["rrf_2_1_20"]) for q in q_entries]),
        "rrf_weight_3_1": ("Hybrid RRF (3:1 Sparse:Dense)", [_chunk_ids(q["rrf_3_1_20"]) for q in q_entries]),
    }
    rrf_weighting_out: dict[str, Any] = {}
    for cfg_id, (desc, ranked) in rrf_pools.items():
        q_scores = compute_query_scores(ranked, queries, chunk_labels, has_strict_chunk)
        agg = aggregate_split_metrics(q_scores, splits_indices["combined"], has_strict_chunk, queries)
        lat_info = lat_systems[cfg_id]
        entry = {
            "config_id": cfg_id,
            "description": desc,
            "category": "RRF Weighting",
            "ndcg_at_10": agg["ndcg_at_10"],
            "mrr_strict": agg["mean_mrr_strict"],
            "p5_strict": agg["mean_p5_strict"],
            "unjudged_at_10": agg["unjudged_at_10"],
            "p50_latency_ms": lat_info["p50_latency_ms"],
            "p95_latency_ms": lat_info["p95_latency_ms"],
        }
        rrf_weighting_out[cfg_id] = entry
        quality_latency_table.append(entry)

    depth_ablation_by_split: dict[str, dict[str, Any]] = {s: {} for s in splits_indices}
    for depth in (10, 15, 20, 50):
        ranked_d = [
            _chunk_ids(
                rank_candidates(
                    q[prod_pool_key][:depth],
                    score_key,
                    max_chunks_per_job=100,
                    top_k=min(20, depth),
                )
            )
            for q in q_entries
        ]
        q_scores_d = compute_query_scores(ranked_d, queries, chunk_labels, has_strict_chunk)
        lat_d = lat_systems[f"depth_{depth}"]
        for split_name, indices in splits_indices.items():
            agg = aggregate_split_metrics(q_scores_d, indices, has_strict_chunk, queries)
            d_entry = {
                "split": split_name,
                "depth": depth,
                "total_queries": agg["total_queries"],
                "strict_queries_evaluated": agg["strict_queries_evaluated"],
                "ndcg_at_5": agg["mean_ndcg_at_5"],
                "ndcg_at_10": agg["ndcg_at_10"],
                "mrr_strict": agg["mean_mrr_strict"],
                "p5_strict": agg["mean_p5_strict"],
                "recall_at_20_strict": agg["mean_recall_at_20_strict"],
                "unjudged_at_10": agg["unjudged_at_10"],
                "p50_latency_ms": lat_d["p50_latency_ms"],
                "p95_latency_ms": lat_d["p95_latency_ms"],
                "stage_latency": lat_d["stage_latency"],
            }
            depth_ablation_by_split[split_name][f"depth_{depth}"] = d_entry
            if split_name == "combined":
                quality_latency_table.append({
                    "config_id": f"rerank_depth_{depth}",
                    "description": (
                        f"Hybrid ({int(rrf_sparse_weight)}:{int(rrf_dense_weight)} RRF) + "
                        f"Reranker (Depth {depth}, {short_dtype}, len={rerank_max_len})"
                    ),
                    "category": "Rerank Depth",
                    "ndcg_at_10": agg["ndcg_at_10"],
                    "mrr_strict": agg["mean_mrr_strict"],
                    "p5_strict": agg["mean_p5_strict"],
                    "unjudged_at_10": agg["unjudged_at_10"],
                    "p50_latency_ms": lat_d["p50_latency_ms"],
                    "p95_latency_ms": lat_d["p95_latency_ms"],
                })

    first_stage_pools = {
        "dense_to_rerank": (f"Dense -> Rerank (Depth 15, {short_dtype}, len={rerank_max_len})", "dense_20"),
        "sparse_to_rerank": (f"Sparse -> Rerank (Depth 15, {short_dtype}, len={rerank_max_len})", "sparse_20"),
        "hybrid_to_rerank": (f"Hybrid RRF (1:1) -> Rerank (Depth 15, {short_dtype}, len={rerank_max_len})", "hybrid_50"),
    }
    if prod_pool_key == "rrf_3_1_50":
        first_stage_pools["weighted_hybrid_to_rerank"] = (
            f"Hybrid RRF ({int(rrf_sparse_weight)}:{int(rrf_dense_weight)}) -> Rerank (Depth 15, {short_dtype}, len={rerank_max_len})",
            "rrf_3_1_50",
        )
    first_stage_scores: dict[str, dict[str, list[float]]] = {}
    first_stage_ablation: list[dict[str, Any]] = []
    for fs_key, (desc, pool_field) in first_stage_pools.items():
        ranked_fs = [
            _chunk_ids(
                rank_candidates(
                    q[pool_field][:15],
                    score_key,
                    max_chunks_per_job=100,
                    top_k=15,
                )
            )
            for q in q_entries
        ]
        fs_q_scores = compute_query_scores(ranked_fs, queries, chunk_labels, has_strict_chunk)
        first_stage_scores[fs_key] = fs_q_scores
        agg = aggregate_split_metrics(fs_q_scores, splits_indices["combined"], has_strict_chunk, queries)
        first_stage_ablation.append({
            "first_stage": fs_key,
            "description": desc,
            "ndcg_at_10": agg["ndcg_at_10"],
            "mrr_strict": agg["mean_mrr_strict"],
            "p5_strict": agg["mean_p5_strict"],
            "unjudged_at_10": agg["unjudged_at_10"],
        })

    first_stage_paired = {
        "hybrid_vs_sparse_rerank": compare_systems_paired(
            first_stage_scores["hybrid_to_rerank"],
            first_stage_scores["sparse_to_rerank"],
            splits_indices["combined"],
            has_strict_chunk,
            metrics=("ndcg_at_10", "mrr_strict", "p5_strict"),
        ),
        "hybrid_vs_dense_rerank": compare_systems_paired(
            first_stage_scores["hybrid_to_rerank"],
            first_stage_scores["dense_to_rerank"],
            splits_indices["combined"],
            has_strict_chunk,
            metrics=("ndcg_at_10", "mrr_strict", "p5_strict"),
        ),
        "sparse_vs_dense_rerank": compare_systems_paired(
            first_stage_scores["sparse_to_rerank"],
            first_stage_scores["dense_to_rerank"],
            splits_indices["combined"],
            has_strict_chunk,
            metrics=("ndcg_at_10", "mrr_strict", "p5_strict"),
        ),
    }

    comb_rows = {r["system_name"]: r for r in splits_out["combined"]["ablation_table"]}
    rerank_row = comb_rows["hybrid_reranker"]
    rrf_row = comb_rows["hybrid_rrf"]

    baseline_live_lat = lat_systems.get("hybrid_rrf_dedup") or lat_systems["hybrid_rrf"]
    shipped_live_lat = lat_systems["shipped_default"]
    live_latency_delta = {
        "delta_p50_ms": round(shipped_live_lat["p50_latency_ms"] - baseline_live_lat["p50_latency_ms"], 2),
        "delta_p95_ms": round(shipped_live_lat["p95_latency_ms"] - baseline_live_lat["p95_latency_ms"], 2),
        "delta_mean_ms": round(shipped_live_lat["mean_latency_ms"] - baseline_live_lat["mean_latency_ms"], 2),
    }

    runtime_config = {
        "rrf_sparse_weight": rrf_sparse_weight,
        "rrf_dense_weight": rrf_dense_weight,
        "rerank_max_length": rerank_max_len,
        "rerank_dtype": rerank_dtype,
        "device": rerank_device,
        "prefetch_limit": int(cand_meta["prefetch_limit"]),
        "max_chunks_per_job": int(cand_meta["max_chunks_per_job"]),
        "top_k": int(cand_meta.get("top_k", 5)),
    }

    resolved_cv_benchmark_path = (
        cv_benchmark_path if cv_benchmark_path is not None else CV_BENCHMARK_CACHE_PATH
    )
    cv_benchmark_data: dict[str, Any]
    if resolved_cv_benchmark_path.exists():
        with resolved_cv_benchmark_path.open("r", encoding="utf-8") as f:
            cv_benchmark_data = json.load(f)
    else:
        cv_benchmark_data = {
            "evaluated": False,
            "status": "not_evaluated",
            "note": "CV matching benchmark has not been run yet. Run `python eval/run.py --stages cv-eval`.",
        }

    results = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "git_commit": _get_git_commit(),
        "index_metadata": {
            "qdrant_mode": cand_meta["qdrant_mode"],
            "collection_name": cand_meta["collection_name"],
            "indexed_chunks": cand_meta["indexed_chunks"],
        },
        "total_queries": total_q,
        "easy_queries": easy_count,
        "hard_queries": hard_count,
        "strict_queries_evaluated": len(strict_idx_chunk),
        "excluded_zero_strict_queries": excluded_chunk,
        "runtime_config": runtime_config,
        "default_retrieval_config": (
            f"hybrid_reranker (rrf={rrf_sparse_weight:g}:{rrf_dense_weight:g}, "
            f"prefetch={cand_meta['prefetch_limit']}, "
            f"max_chunks_per_job={cand_meta['max_chunks_per_job']}, "
            f"dtype={rerank_dtype}, "
            f"max_length={rerank_max_len}, "
            f"device={rerank_device})"
        ),
        "label_validation": "Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.",
        "judge_provenance": {
            **label_stats,
            "inter_judge_agreement": judge_agreement,
        },
        "latency_metadata": lat_data["metadata"],
        "live_pipeline": {
            "config": {
                "top_k": 10,
                "prefetch_limit": cand_meta["prefetch_limit"],
                "max_chunks_per_job": cand_meta["max_chunks_per_job"],
                "rrf_sparse_weight": rrf_sparse_weight,
                "rrf_dense_weight": rrf_dense_weight,
                "rerank_max_length": rerank_max_len,
                "reranker_max_length": rerank_max_len,
                "rerank_dtype": rerank_dtype,
                "reranker_dtype": rerank_dtype,
                "device": rerank_device,
            },
            "latency": shipped_live_lat,
            "baseline_latency": baseline_live_lat,
            "latency_delta_ms": live_latency_delta,
            "splits": live_splits,
        },
        "ablation_table": splits_out["combined"]["ablation_table"],
        "splits": splits_out,
        "paired_tests": splits_out["combined"]["paired_tests"],
        "extra_ablations": {
            "rrf_weighting": rrf_weighting_out,
            "depth_ablation_by_split": depth_ablation_by_split,
            "first_stage_ablation": first_stage_ablation,
            "first_stage_paired_tests": first_stage_paired,
        },
        "quality_latency_table": quality_latency_table,
        "reranker_uplift": {
            "definition": (
                f"Delta between updated Hybrid + Reranker ({rrf_sparse_weight:g}:{rrf_dense_weight:g} RRF, "
                f"max_length={rerank_max_len}) and prior 1:1 Hybrid RRF baseline on Combined chunk-level ablation."
            ),
            "delta_ndcg_at_10": round(rerank_row["ndcg_at_10"] - rrf_row["ndcg_at_10"], 4),
            "delta_mrr_strict": round(rerank_row["mean_mrr_strict"] - rrf_row["mean_mrr_strict"], 4),
            "delta_p5_strict": round(rerank_row["mean_p5_strict"] - rrf_row["mean_p5_strict"], 4),
            "delta_p50_latency_ms": round(rerank_row["p50_latency_ms"] - rrf_row["p50_latency_ms"], 2),
            "delta_p95_latency_ms": round(rerank_row["p95_latency_ms"] - rrf_row["p95_latency_ms"], 2),
        },
        "cv_benchmark": cv_benchmark_data,
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    with results_json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved evaluation results to %s", results_json_path)
    return results
