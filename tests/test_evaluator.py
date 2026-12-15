"""Unit tests for the unified eval.metrics module and report generation."""

from __future__ import annotations

import json

import pytest

from eval.metrics import (
    aggregate_split_metrics,
    compare_systems_paired,
    compute_bootstrap_ci,
    compute_latency_percentiles,
    compute_mrr,
    compute_ndcg_at_k,
    compute_paired_bootstrap_test,
    compute_precision_recall,
    compute_query_scores,
    compute_strict_mask,
    extract_distinct_job_ids,
    load_labels,
    rank_candidates,
)
from eval.report import render_results_markdown


def test_compute_precision_recall() -> None:
    """Verify Precision@K and Recall@K calculations."""
    retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    relevant = {"doc1", "doc3", "doc8"}

    p5, r5 = compute_precision_recall(retrieved, relevant, k=5)
    assert p5 == 0.4
    assert pytest.approx(r5, rel=1e-3) == 0.6667

    p2, r2 = compute_precision_recall(retrieved, relevant, k=2)
    assert p2 == 0.5
    assert pytest.approx(r2, rel=1e-3) == 0.3333
    assert compute_precision_recall(retrieved, set(), k=5) == (0.0, 0.0)


def test_compute_mrr() -> None:
    """Verify MRR returns 0.0 when relevant set is empty or unretrieved."""
    retrieved = ["doc1", "doc2", "doc3", "doc4"]
    assert compute_mrr(retrieved, {"doc1"}) == 1.0
    assert compute_mrr(retrieved, {"doc3", "doc4"}) == pytest.approx(1.0 / 3.0)
    assert compute_mrr(retrieved, {"doc9"}) == 0.0
    assert compute_mrr(retrieved, set()) == 0.0


def test_compute_ndcg_at_k() -> None:
    """Verify nDCG@K calculations."""
    scores = {"doc_best": 2, "doc_good": 1, "doc_bad": 0}
    assert compute_ndcg_at_k(["doc_best", "doc_good", "doc_bad"], scores, k=3) == 1.0
    assert pytest.approx(compute_ndcg_at_k(["doc_good", "doc_best", "doc_bad"], scores, k=3), rel=1e-3) == 0.7967
    assert compute_ndcg_at_k(["doc_bad", "doc_other"], scores, k=3) == 0.0
    assert compute_ndcg_at_k([], {"d1": 1}, k=5) == 0.0
    assert compute_ndcg_at_k(["d1"], {}, k=5) == 0.0
    assert compute_ndcg_at_k([], {}, k=5) == 1.0


def test_compute_latency_percentiles() -> None:
    """Verify p50 and p95 latency percentiles."""
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    p50, p95 = compute_latency_percentiles(latencies)
    assert p50 == 55.0
    assert p95 == 95.5
    assert compute_latency_percentiles([42.0]) == (42.0, 42.0)
    assert compute_latency_percentiles([]) == (0.0, 0.0)


def test_zero_strict_exclusion_applied_uniformly() -> None:
    """Verify queries without score==2 targets are excluded from all strict metrics and paired tests."""
    queries = [
        {"query_id": "q1"},
        {"query_id": "q2"},  # zero strict targets (only score 1)
        {"query_id": "q3"},
    ]
    labels = {
        "q1": {"c1": 2, "c2": 1},
        "q2": {"c3": 1},
        "q3": {"c4": 2},
    }
    has_strict, strict_idx, excluded = compute_strict_mask(queries, labels)
    assert has_strict == [True, False, True]
    assert strict_idx == [0, 2]
    assert excluded == ["q2"]

    sys_a = [["c1", "c2"], ["c3"], ["c4"]]
    sys_b = [["c2", "c1"], ["c3"], ["c9", "c4"]]

    scores_a = compute_query_scores(sys_a, queries, labels, has_strict)
    scores_b = compute_query_scores(sys_b, queries, labels, has_strict)

    agg_a = aggregate_split_metrics(scores_a, [0, 1, 2], has_strict, queries, ci_resamples=200)
    assert agg_a["total_queries"] == 3
    assert agg_a["strict_queries_evaluated"] == 2
    assert agg_a["excluded_zero_strict_queries"] == ["q2"]
    assert agg_a["mean_mrr_strict"] == 1.0  # q1=1.0, q3=1.0; q2 excluded
    assert agg_a["mean_p5_strict"] == pytest.approx(0.2)  # (1/5 + 1/5)/2

    paired = compare_systems_paired(scores_a, scores_b, [0, 1, 2], has_strict, n_resamples=200)
    assert paired["ndcg_at_10"]["n_queries"] == 3
    assert paired["mrr_strict"]["n_queries"] == 2
    assert paired["p5_strict"]["n_queries"] == 2
    assert paired["recall_at_20_strict"]["n_queries"] == 2


def test_rank_candidates_and_job_dedup(tmp_path) -> None:
    """Verify candidate ranking, job dedup, and max-pooled job labels."""
    cands = [
        {"chunk_id": "j1_0", "job_id": "j1", "score": 0.9},
        {"chunk_id": "j1_1", "job_id": "j1", "score": 0.85},
        {"chunk_id": "j2_0", "job_id": "j2", "score": 0.7},
    ]
    deduped = rank_candidates(cands, "score", max_chunks_per_job=1, top_k=5)
    assert [c["chunk_id"] for c in deduped] == ["j1_0", "j2_0"]
    assert extract_distinct_job_ids(cands) == ["j1", "j2"]

    lbl_file = tmp_path / "labels.jsonl"
    lbl_file.write_text(
        json.dumps({"query_id": "q1", "chunk_id": "j1_0", "score": 2}) + "\n"
        + json.dumps({"query_id": "q1", "chunk_id": "j1_1", "score": 1}) + "\n"
        + json.dumps({"query_id": "q1", "chunk_id": "j2_0", "score": 0}) + "\n",
        encoding="utf-8",
    )
    chunk_lbl, job_lbl, stats = load_labels(lbl_file)
    assert chunk_lbl["q1"]["j1_0"] == 2
    assert job_lbl["q1"]["j1"] == 2
    assert job_lbl["q1"]["j2"] == 0
    assert stats["total_ratings"] == 3


def test_bootstrap_determinism() -> None:
    """Verify bootstrap CI and paired bootstrap test are deterministic."""
    a = [0.5, 0.7, 0.8, 0.4, 0.9]
    b = [0.4, 0.5, 0.6, 0.4, 0.7]
    assert compute_bootstrap_ci(a, n_resamples=500, seed=42) == compute_bootstrap_ci(a, n_resamples=500, seed=42)
    t1 = compute_paired_bootstrap_test(a, b, n_resamples=500, seed=42)
    t2 = compute_paired_bootstrap_test(a, b, n_resamples=500, seed=42)
    assert t1 == t2


def test_render_results_markdown_smoke() -> None:
    """Verify report renderer runs cleanly from a results dict."""
    sample = {
        "timestamp": "2026-12-15 00:00:00 UTC",
        "git_commit": "abc1234",
        "index_metadata": {"collection_name": "career_pilot_jobs", "qdrant_mode": "server", "indexed_chunks": 35963},
        "total_queries": 90,
        "easy_queries": 60,
        "hard_queries": 30,
        "strict_queries_evaluated": 85,
        "excluded_zero_strict_queries": ["q23", "q36", "q57", "h23", "h26"],
        "default_retrieval_config": "hybrid_reranker",
        "label_validation": "LLM-judged",
        "judge_provenance": {"total_ratings": 7449, "unique_queries": 90, "judge_models": ["gemini-3.1-flash-lite"], "inter_judge_agreement": {}},
        "latency_metadata": {"device": "cuda", "dtype": "float32", "max_length": 192, "warmup_queries": 3, "total_queries": 90},
        "live_pipeline": {
            "config": {"top_k": 10, "prefetch_limit": 15, "max_chunks_per_job": 1, "reranker_dtype": "float32", "reranker_max_length": 192},
            "latency": {"mean_latency_ms": 100.0, "p50_latency_ms": 95.0, "p95_latency_ms": 120.0, "stage_latency": {"encoding_ms": 10.0, "search_ms": 30.0, "rerank_ms": 60.0}},
            "splits": {
                k: {
                    "total_queries": 90,
                    "strict_queries": 85,
                    "hybrid_rrf": {"job_level": {"ndcg_at_10": 0.5, "mean_p5_strict": 0.3, "mean_p5_lenient": 0.7, "unjudged_at_10": 0.1, "ci_95": {"ndcg_at_10": [0.4, 0.6], "p5_strict": [0.2, 0.4], "p5_lenient": [0.6, 0.8]}}, "chunk_level": {"ndcg_at_10": 0.4, "mean_p5_strict": 0.2}},
                    "shipped_default": {"job_level": {"ndcg_at_10": 0.6, "mean_p5_strict": 0.4, "mean_p5_lenient": 0.8, "unjudged_at_10": 0.1, "ci_95": {"ndcg_at_10": [0.5, 0.7], "p5_strict": [0.3, 0.5], "p5_lenient": [0.7, 0.9]}}, "chunk_level": {"ndcg_at_10": 0.5, "mean_p5_strict": 0.3}},
                    "paired_bootstrap_test": {"job_level": {m: {"delta_mean": 0.1, "ci_95": [0.05, 0.15], "p_value": 0.001, "statistically_significant": True, "n_queries": 85} for m in ("ndcg_at_10", "p5_strict", "p5_lenient")}},
                }
                for k in ("combined", "easy", "hard")
            },
        },
        "splits": {
            k: {
                "total_queries": 90,
                "strict_queries_evaluated": 85,
                "ablation_table": [
                    {
                        "system_name": s,
                        "mean_p5_lenient": 0.7,
                        "mean_p5_strict": 0.3,
                        "mean_ndcg_at_5": 0.5,
                        "ndcg_at_10": 0.55,
                        "mean_mrr_strict": 0.6,
                        "mean_recall_at_20_strict": 0.35,
                        "unjudged_at_10": 0.1,
                        "ci_95": {"ndcg_at_10": [0.5, 0.6]},
                        "p50_latency_ms": 100.0,
                        "p95_latency_ms": 120.0,
                    }
                    for s in ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranker")
                ],
            }
            for k in ("combined", "easy", "hard")
        },
        "paired_tests": {
            comp: {m: {"delta_mean": 0.1, "ci_95": [0.05, 0.15], "p_value": 0.001, "statistically_significant": True, "n_queries": 85} for m in ("ndcg_at_10", "mrr_strict", "p5_strict")}
            for comp in ("reranker_vs_hybrid_rrf", "reranker_vs_sparse_only", "hybrid_rrf_vs_sparse_only", "hybrid_rrf_vs_dense_only")
        },
        "extra_ablations": {
            "rrf_weighting": {
                k: {"description": k, "ndcg_at_10": 0.5, "mrr_strict": 0.5, "p5_strict": 0.3, "unjudged_at_10": 0.1, "p50_latency_ms": 100.0, "p95_latency_ms": 110.0}
                for k in ("rrf_weight_1_1", "rrf_weight_2_1", "rrf_weight_3_1")
            },
            "depth_ablation_by_split": {
                sp: {
                    f"depth_{d}": {"depth": d, "total_queries": 90, "strict_queries_evaluated": 85, "ndcg_at_5": 0.5, "ndcg_at_10": 0.55, "mrr_strict": 0.6, "p5_strict": 0.35, "unjudged_at_10": 0.1, "p50_latency_ms": 100.0, "p95_latency_ms": 120.0}
                    for d in (10, 15, 20, 50)
                }
                for sp in ("combined", "easy", "hard")
            },
            "first_stage_ablation": [
                {"description": "Dense -> Rerank", "ndcg_at_10": 0.5, "mrr_strict": 0.5, "p5_strict": 0.3, "unjudged_at_10": 0.1}
            ],
        },
        "cv_benchmark": {"evaluated": False, "status": "not_evaluated", "note": "Not evaluated."},
    }
    md = render_results_markdown(sample)
    assert "35,963 indexed chunks" in md
    assert "not_evaluated" in md


def test_stage_compute_metrics_uses_measured_latencies_and_strict_mask(tmp_path, monkeypatch) -> None:
    """Verify stage_compute_metrics reads latencies from file and applies strict mask uniformly."""
    import eval.pipeline as ep

    easy_q = tmp_path / "queries.jsonl"
    hard_q = tmp_path / "queries_hard.jsonl"
    labels_p = tmp_path / "labels.jsonl"
    ja_p = tmp_path / "ja.json"
    cands_p = tmp_path / "candidates.json"
    lats_p = tmp_path / "latencies.json"
    out_p = tmp_path / "results.json"

    easy_q.write_text(
        json.dumps({"query_id": "q1", "query": "python"}) + "\n"
        + json.dumps({"query_id": "q2", "query": "java"}) + "\n",
        encoding="utf-8",
    )
    hard_q.write_text(
        json.dumps({"query_id": "h1", "query": "distributed"}) + "\n",
        encoding="utf-8",
    )
    # q2 has no score==2 target -> excluded from strict metrics (N_strict = 2/3)
    labels_p.write_text(
        json.dumps({"query_id": "q1", "chunk_id": "j1_0", "score": 2, "judge_model": "gemini-3.1-flash-lite"}) + "\n"
        + json.dumps({"query_id": "q2", "chunk_id": "j2_0", "score": 1, "judge_model": "gemini-3.1-flash-lite"}) + "\n"
        + json.dumps({"query_id": "h1", "chunk_id": "j3_0", "score": 2, "judge_model": "gemini-3.1-flash-lite"}) + "\n",
        encoding="utf-8",
    )
    ja_p.write_text(json.dumps({"sample_size": 300, "seed": 42, "exact_agreement_pct": 72.0, "quadratic_weighted_kappa": 0.6815}), encoding="utf-8")

    def _entry(qid: str, cid: str, jid: str) -> dict:
        c = {"chunk_id": cid, "job_id": jid, "rerank_score_len192": 1.0}
        return {
            "query_id": qid,
            "query": qid,
            "shipped_default": [c],
            "hybrid_rrf_dedup": [c],
            "dense_20": [c],
            "sparse_20": [c],
            "hybrid_50": [c],
            "rrf_2_1_20": [c],
            "rrf_3_1_20": [c],
        }

    cands_p.write_text(
        json.dumps({
            "metadata": {
                "qdrant_mode": "server",
                "collection_name": "career_pilot_jobs",
                "indexed_chunks": 35963,
                "reranker_device": "cuda",
                "reranker_dtype": "float32",
                "reranker_max_length": 192,
                "prefetch_limit": 15,
                "max_chunks_per_job": 1,
            },
            "queries": [_entry("q1", "j1_0", "j1"), _entry("q2", "j2_0", "j2"), _entry("h1", "j3_0", "j3")],
        }),
        encoding="utf-8",
    )
    lats_p.write_text(
        json.dumps({
            "metadata": {"device": "cuda", "dtype": "float32", "max_length": 192, "warmup_queries": 3, "total_queries": 3},
            "systems": {
                k: {"p50_latency_ms": 123.4, "p95_latency_ms": 234.5, "mean_latency_ms": 130.0, "stage_latency": {"encoding_ms": 10.0, "search_ms": 20.0, "rerank_ms": 100.0, "total_ms": 130.0}}
                for k in ("dense_only", "sparse_only", "hybrid_rrf", "shipped_default", "rrf_weight_1_1", "rrf_weight_2_1", "rrf_weight_3_1", "depth_10", "depth_15", "depth_20", "depth_50")
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(ep, "QUERIES_EASY_PATH", easy_q)
    monkeypatch.setattr(ep, "QUERIES_HARD_PATH", hard_q)
    monkeypatch.setattr(ep, "LABELS_PATH", labels_p)
    monkeypatch.setattr(ep, "JUDGE_AGREEMENT_PATH", ja_p)
    monkeypatch.setattr(ep, "CV_BENCHMARK_CACHE_PATH", tmp_path / "cv_benchmark.json")

    res = ep.stage_compute_metrics(candidates_path=cands_p, latencies_path=lats_p, results_json_path=out_p)
    assert res["strict_queries_evaluated"] == 2
    assert res["excluded_zero_strict_queries"] == ["q2"]
    assert res["cv_benchmark"]["status"] == "not_evaluated"
    assert res["runtime_config"]["rerank_max_length"] == 192
    assert res["ablation_table"][0]["p50_latency_ms"] == 123.4
    assert res["extra_ablations"]["depth_ablation_by_split"]["combined"]["depth_15"]["p50_latency_ms"] == 123.4


def test_render_results_markdown_with_evaluated_cv_benchmark() -> None:
    """Verify report renderer surfaces evaluated CV benchmark metrics and automated-judge disclosure."""
    sample = {
        "timestamp": "2026-12-15 00:00:00 UTC",
        "git_commit": "abc1234",
        "index_metadata": {"collection_name": "career_pilot_jobs", "qdrant_mode": "server", "indexed_chunks": 35963},
        "total_queries": 90,
        "easy_queries": 60,
        "hard_queries": 30,
        "strict_queries_evaluated": 86,
        "excluded_zero_strict_queries": ["q23", "q36", "q57", "h23"],
        "runtime_config": {
            "rrf_sparse_weight": 3.0,
            "rrf_dense_weight": 1.0,
            "rerank_max_length": 384,
            "rerank_dtype": "torch.float32",
            "device": "cuda",
        },
        "default_retrieval_config": "hybrid_reranker (rrf=3:1, max_length=384)",
        "label_validation": "Relevance labels are LLM-judged (gemini-3.1-flash-lite), not human-validated.",
        "judge_provenance": {
            "total_ratings": 9050,
            "unique_queries": 90,
            "judge_models": ["gemini-3.1-flash-lite"],
            "inter_judge_agreement": {
                "sample_size": 300,
                "seed": 42,
                "original_judge": "gemini-3.1-flash-lite",
                "extended_judge": "gemini-3.5-flash-lite",
                "exact_agreement_pct": 72.0,
                "quadratic_weighted_kappa": 0.6815,
            },
        },
        "latency_metadata": {"device": "cuda", "dtype": "torch.float32", "max_length": 384, "warmup_queries": 3, "total_queries": 90},
        "live_pipeline": {
            "config": {"top_k": 10, "prefetch_limit": 15, "max_chunks_per_job": 1, "rrf_sparse_weight": 3.0, "rrf_dense_weight": 1.0, "rerank_max_length": 384, "rerank_dtype": "torch.float32"},
            "latency": {"mean_latency_ms": 900.0, "p50_latency_ms": 890.0, "p95_latency_ms": 950.0, "stage_latency": {"encoding_ms": 80.0, "search_ms": 20.0, "rerank_ms": 800.0}},
            "baseline_latency": {"mean_latency_ms": 110.0, "p50_latency_ms": 105.0, "p95_latency_ms": 125.0},
            "latency_delta_ms": {"delta_p50_ms": 785.0, "delta_p95_ms": 825.0, "delta_mean_ms": 790.0},
            "splits": {
                k: {
                    "total_queries": 90,
                    "strict_queries": 86,
                    "hybrid_rrf": {"job_level": {"ndcg_at_10": 0.5, "mean_p5_strict": 0.3, "mean_p5_lenient": 0.7, "unjudged_at_10": 0.0, "ci_95": {"ndcg_at_10": [0.4, 0.6], "p5_strict": [0.2, 0.4], "p5_lenient": [0.6, 0.8]}}, "chunk_level": {"ndcg_at_10": 0.4, "mean_p5_strict": 0.2, "unjudged_at_10": 0.0}},
                    "shipped_default": {"job_level": {"ndcg_at_10": 0.6, "mean_p5_strict": 0.4, "mean_p5_lenient": 0.8, "unjudged_at_10": 0.05, "ci_95": {"ndcg_at_10": [0.5, 0.7], "p5_strict": [0.3, 0.5], "p5_lenient": [0.7, 0.9]}}, "chunk_level": {"ndcg_at_10": 0.5, "mean_p5_strict": 0.3, "unjudged_at_10": 0.05}},
                    "paired_bootstrap_test": {"job_level": {m: {"delta_mean": 0.1, "ci_95": [0.05, 0.15], "p_value": 0.001, "statistically_significant": True, "n_queries": 86} for m in ("ndcg_at_10", "p5_strict", "p5_lenient")}},
                }
                for k in ("combined", "easy", "hard")
            },
        },
        "splits": {
            k: {
                "total_queries": 90,
                "strict_queries_evaluated": 86,
                "ablation_table": [
                    {
                        "system_name": s,
                        "mean_p5_lenient": 0.7,
                        "mean_p5_strict": 0.3,
                        "mean_ndcg_at_5": 0.5,
                        "ndcg_at_10": 0.55,
                        "mean_mrr_strict": 0.6,
                        "mean_recall_at_20_strict": 0.35,
                        "unjudged_at_10": 0.02,
                        "ci_95": {"ndcg_at_10": [0.5, 0.6]},
                        "p50_latency_ms": 100.0,
                        "p95_latency_ms": 120.0,
                    }
                    for s in ("dense_only", "sparse_only", "hybrid_rrf", "hybrid_reranker")
                ],
            }
            for k in ("combined", "easy", "hard")
        },
        "paired_tests": {
            comp: {m: {"delta_mean": 0.1, "ci_95": [0.05, 0.15], "p_value": 0.001, "statistically_significant": True, "n_queries": 86} for m in ("ndcg_at_10", "mrr_strict", "p5_strict")}
            for comp in ("reranker_vs_hybrid_rrf", "reranker_vs_sparse_only", "hybrid_rrf_vs_sparse_only", "hybrid_rrf_vs_dense_only")
        },
        "extra_ablations": {
            "rrf_weighting": {
                k: {"description": k, "ndcg_at_10": 0.5, "mrr_strict": 0.5, "p5_strict": 0.3, "unjudged_at_10": 0.0, "p50_latency_ms": 100.0, "p95_latency_ms": 110.0}
                for k in ("rrf_weight_1_1", "rrf_weight_2_1", "rrf_weight_3_1")
            },
            "depth_ablation_by_split": {
                sp: {
                    f"depth_{d}": {"depth": d, "total_queries": 90, "strict_queries_evaluated": 86, "ndcg_at_5": 0.5, "ndcg_at_10": 0.55, "mrr_strict": 0.6, "p5_strict": 0.35, "unjudged_at_10": 0.02, "p50_latency_ms": 100.0, "p95_latency_ms": 120.0}
                    for d in (10, 15, 20, 50)
                }
                for sp in ("combined", "easy", "hard")
            },
            "first_stage_ablation": [
                {"description": "Dense -> Rerank", "ndcg_at_10": 0.5, "mrr_strict": 0.5, "p5_strict": 0.3, "unjudged_at_10": 0.0}
            ],
        },
        "cv_benchmark": {
            "evaluated": True,
            "status": "evaluated",
            "num_cvs": 20,
            "role_hit_at_5": 0.95,
            "mean_skill_precision": 1.0,
            "mean_skill_recall": 1.0,
            "mean_skill_f1": 1.0,
            "zero_skill_top5_count": 2,
            "zero_skill_leak_count": 0,
            "zero_skill_leak_rate": 0.0,
            "non_ai_cvs_count": 15,
            "forbidden_bias_count": 0,
            "forbidden_bias_rate": 0.0,
            "mean_latency_ms": 210.5,
            "p50_latency_ms": 205.0,
            "p95_latency_ms": 240.0,
            "reranker_enabled": True,
            "reranker_max_length": 384,
            "reranker_dtype": "torch.float32",
            "device": "cuda",
            "track_summary": {
                "Backend Python": {"num_cvs": 3, "role_hit_at_5": 1.0, "mean_skill_f1": 1.0, "forbidden_bias_rate": 0.0}
            },
        },
    }
    md = render_results_markdown(sample)
    assert "0.6815" in md
    assert "Automated-Judge Limitation" in md
    assert "Role Hit@5" in md
    assert "95.0%" in md
    assert "Backend Python" in md
