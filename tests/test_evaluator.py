"""Unit tests for the CareerPilot evaluation suite."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from careerpilot.cv_matcher import CVMatchReport, CandidateProfile, SkillGapAnalysis
from careerpilot.evaluator import (
    CareerPilotEvaluator,
    compute_latency_percentiles,
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_recall,
    compute_set_f1,
)
from careerpilot.retriever import RetrievalResponse, SourceCitation


def test_compute_precision_recall():
    """Verify Precision@K and Recall@K calculations."""
    retrieved = ["doc1", "doc2", "doc3", "doc4", "doc5"]
    relevant = {"doc1", "doc3", "doc8"}

    p5, r5 = compute_precision_recall(retrieved, relevant, k=5)
    # 2 hits out of 5 retrieved -> Precision = 2/5 = 0.4
    assert p5 == 0.4
    # 2 hits out of 3 total relevant -> Recall = 2/3 = 0.6667
    assert pytest.approx(r5, rel=1e-3) == 0.6667

    p2, r2 = compute_precision_recall(retrieved, relevant, k=2)
    # 1 hit ("doc1") out of 2 retrieved -> Precision = 1/2 = 0.5
    assert p2 == 0.5
    assert pytest.approx(r2, rel=1e-3) == 0.3333


def test_compute_mrr():
    """Verify Mean Reciprocal Rank (MRR) computation."""
    retrieved = ["doc1", "doc2", "doc3", "doc4"]

    # First relevant at rank 1
    assert compute_mrr(retrieved, {"doc1"}) == 1.0

    # First relevant at rank 3
    assert compute_mrr(retrieved, {"doc3", "doc4"}) == pytest.approx(1.0 / 3.0)

    # No relevant docs retrieved
    assert compute_mrr(retrieved, {"doc9"}) == 0.0

    # Empty relevant set
    assert compute_mrr(retrieved, set()) == 0.0


def test_compute_set_f1():
    """Verify set-based precision, recall, and F1 calculations."""
    pred = ["Python", "Docker", "AWS"]
    gt = ["python", "docker", "kubernetes"]

    p, r, f1 = compute_set_f1(pred, gt)
    # Common: "python", "docker" (2)
    # Precision: 2/3 = 0.6667
    # Recall: 2/3 = 0.6667
    # F1: 0.6667
    assert pytest.approx(p, rel=1e-3) == 0.6667
    assert pytest.approx(r, rel=1e-3) == 0.6667
    assert pytest.approx(f1, rel=1e-3) == 0.6667

    # Disjoint
    p, r, f1 = compute_set_f1(["Go"], ["Rust"])
    assert p == 0.0
    assert r == 0.0
    assert f1 == 0.0


def test_evaluator_retrieval_mock(tmp_path):
    """Verify evaluate_retrieval with mocked retriever."""
    queries_file = tmp_path / "queries.json"
    queries_file.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "query": "Python Engineer",
                    "category": "Backend",
                    "expected_skills": ["python"],
                }
            ]
        ),
        encoding="utf-8",
    )

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = RetrievalResponse(
        query="Python Engineer",
        total_candidates=1,
        citations=[
            SourceCitation(
                chunk_id="chunk_1",
                job_id="job_1",
                title="Python Backend Engineer",
                company_name="TechCorp",
                location="Remote",
                job_posting_url="https://linkedin.com/jobs/1",
                section_type="requirements",
                content="Expert in Python, FastAPI and SQL.",
                hybrid_score=0.9,
                rerank_score=2.5,
            )
        ],
        grounded_context="Context",
    )

    mock_matcher = MagicMock()
    evaluator = CareerPilotEvaluator(retriever=mock_retriever, cv_matcher=mock_matcher)

    report = evaluator.evaluate_retrieval(queries_path=queries_file, top_k=5)
    assert report.total_queries == 1
    assert report.mean_reciprocal_rank == 1.0
    assert report.mean_precision_at_5 == 0.2  # 1 hit out of 5
    assert report.mean_recall_at_5 == 1.0  # 1 hit out of 1 relevant
    assert "Backend" in report.category_breakdown


def test_evaluator_cv_mock(tmp_path):
    """Verify evaluate_cv_matching with mocked cv_matcher."""
    cv_file = tmp_path / "cvs.json"
    cv_file.write_text(
        json.dumps(
            [
                {
                    "id": "cv1",
                    "name": "Jane Doe",
                    "target_role": "Backend Engineer",
                    "seniority": "Associate",
                    "years_of_experience": 3.0,
                    "ground_truth_skills": ["Python", "PostgreSQL"],
                    "raw_cv": "Jane Doe - 3 years experience with Python and PostgreSQL.",
                }
            ]
        ),
        encoding="utf-8",
    )

    mock_retriever = MagicMock()
    mock_matcher = MagicMock()
    mock_matcher.match_cv.return_value = CVMatchReport(
        candidate_profile=CandidateProfile(
            name="Jane Doe",
            target_role="Backend Engineer",
            years_of_experience=3.0,
            experience_level="Associate",
            technical_skills=["Python", "PostgreSQL"],
            tools_and_frameworks=[],
            raw_summary="",
        ),
        total_jobs_evaluated=1,
        top_matches=[
            SkillGapAnalysis(
                job_id="job1",
                title="Python Developer",
                company_name="Corp",
                location="Remote",
                job_posting_url="https://linkedin.com/jobs/1",
                match_score=0.9,
                fit_percentage=100.0,
                matched_skills=["Python", "PostgreSQL"],
                missing_skills=[],
                required_skills=["Python", "PostgreSQL"],
            )
        ],
        common_missing_skills=[],
    )

    evaluator = CareerPilotEvaluator(retriever=mock_retriever, cv_matcher=mock_matcher)
    report = evaluator.evaluate_cv_matching(cvs_path=cv_file, top_k_jobs=3)

    assert report.total_cvs == 1
    assert report.mean_skill_f1 == 1.0
    assert report.mean_fit_percentage == 100.0
    assert report.fit_by_seniority["Associate"] == 100.0


def test_compute_ndcg_at_k():
    """Verify Normalized Discounted Cumulative Gain (nDCG@K) calculations."""
    # Perfect ranking: highest relevance at top
    retrieved = ["doc_best", "doc_good", "doc_bad"]
    scores = {"doc_best": 2, "doc_good": 1, "doc_bad": 0}
    assert compute_ndcg_at_k(retrieved, scores, k=3) == 1.0

    # Inverted ranking: doc_good (1) before doc_best (2)
    # DCG = (2^1 - 1)/log2(2) + (2^2 - 1)/log2(3) = 1 + 3/1.58496 = 2.89279
    # IDCG = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3) = 3 + 1/1.58496 = 3.63093
    # nDCG = 2.89279 / 3.63093 ≈ 0.7967
    inverted = ["doc_good", "doc_best", "doc_bad"]
    assert pytest.approx(compute_ndcg_at_k(inverted, scores, k=3), rel=1e-3) == 0.7967

    # No relevant items in retrieved list
    unrelated = ["doc_bad", "doc_other"]
    assert compute_ndcg_at_k(unrelated, scores, k=3) == 0.0

    # Empty retrieved or empty scores
    assert compute_ndcg_at_k([], {"d1": 1}, k=5) == 0.0
    assert compute_ndcg_at_k(["d1"], {}, k=5) == 0.0
    assert compute_ndcg_at_k([], {}, k=5) == 1.0
    assert compute_ndcg_at_k(["d1"], {"d1": 0}, k=5) == 0.0
    assert compute_ndcg_at_k(["d1"], {"d1": 1}, k=0) == 0.0


def test_compute_latency_percentiles():
    """Verify p50 and p95 latency percentiles."""
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    p50, p95 = compute_latency_percentiles(latencies)
    assert p50 == 55.0
    assert p95 == 95.5

    # Single value
    p50_single, p95_single = compute_latency_percentiles([42.0])
    assert p50_single == 42.0
    assert p95_single == 42.0

    # Empty list
    assert compute_latency_percentiles([]) == (0.0, 0.0)


def test_evaluator_ablation_mock(tmp_path):
    """Verify evaluate_retrieval_ablation across all four systems with mocked retriever."""
    queries_file = tmp_path / "queries.jsonl"
    queries_file.write_text(
        json.dumps({"query_id": "q1", "query": "Python Engineer", "category": "Backend"}) + "\n",
        encoding="utf-8",
    )

    labels_file = tmp_path / "labels.jsonl"
    labels_file.write_text(
        json.dumps({"query_id": "q1", "chunk_id": "c1", "score": 2, "reason": "Exact role"}) + "\n"
        + json.dumps({"query_id": "q1", "chunk_id": "c2", "score": 1, "reason": "Related"}) + "\n",
        encoding="utf-8",
    )

    mock_retriever = MagicMock()
    mock_retriever.retrieve_dense.return_value = [{"chunk_id": "c2"}, {"chunk_id": "c9"}]
    mock_retriever.retrieve_sparse.return_value = [{"chunk_id": "c9"}, {"chunk_id": "c1"}]
    mock_retriever.retrieve_hybrid_rrf.return_value = [{"chunk_id": "c2"}, {"chunk_id": "c1"}]
    mock_retriever.retrieve_hybrid_reranked.return_value = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]

    mock_matcher = MagicMock()
    evaluator = CareerPilotEvaluator(retriever=mock_retriever, cv_matcher=mock_matcher)

    report = evaluator.evaluate_retrieval_ablation(
        queries_path=queries_file,
        labels_path=labels_file,
        top_k=5,
    )

    assert report.total_queries == 1
    assert "dense_only" in report.systems
    assert "sparse_only" in report.systems
    assert "hybrid_rrf" in report.systems
    assert "hybrid_reranker" in report.systems

    # Hybrid+reranker has c1 at rank 1 (score 2) and c2 at rank 2 (score 1) -> optimal ranking -> nDCG@10 = 1.0, MRR = 1.0
    rerank_res = report.systems["hybrid_reranker"]
    assert rerank_res.mean_ndcg_at_10 == 1.0
    assert rerank_res.mean_mrr == 1.0
    assert rerank_res.mean_precision_at_5 == 0.4  # 2 hits out of 5
    assert rerank_res.mean_recall_at_5 == 1.0  # 2 hits out of 2 relevant


def test_evaluate_job_level_metrics(tmp_path):
    """Verify evaluate_job_level_metrics aggregates chunk scores to jobs correctly."""
    queries_file = tmp_path / "queries.jsonl"
    queries_file.write_text(
        json.dumps({"query_id": "q1", "query": "Python Engineer"}) + "\n"
        + json.dumps({"query_id": "q2", "query": "Data Scientist"}) + "\n",
        encoding="utf-8",
    )

    labels_file = tmp_path / "labels.jsonl"
    labels_file.write_text(
        json.dumps({"query_id": "q1", "chunk_id": "jobA_0", "score": 2}) + "\n"
        + json.dumps({"query_id": "q1", "chunk_id": "jobA_1", "score": 1}) + "\n"
        + json.dumps({"query_id": "q1", "chunk_id": "jobB_0", "score": 1}) + "\n"
        + json.dumps({"query_id": "q2", "chunk_id": "jobC_0", "score": 2}) + "\n",
        encoding="utf-8",
    )

    cache_file = tmp_path / "cache.json"
    cache_data = {
        "query_candidates": [
            {
                "query_info": {"query_id": "q1"},
                "candidates": [
                    {"chunk_id": "jobA_0", "job_id": "jobA", "rerank_score_len192": 0.9},
                    {"chunk_id": "jobA_1", "job_id": "jobA", "rerank_score_len192": 0.8},
                    {"chunk_id": "jobB_0", "job_id": "jobB", "rerank_score_len192": 0.7},
                ],
            },
            {
                "query_info": {"query_id": "q2"},
                "candidates": [
                    {"chunk_id": "jobC_0", "job_id": "jobC", "rerank_score_len192": 0.95},
                ],
            },
        ]
    }
    cache_file.write_text(json.dumps(cache_data), encoding="utf-8")

    evaluator = CareerPilotEvaluator(retriever=MagicMock(), cv_matcher=MagicMock())
    res = evaluator.evaluate_job_level_metrics(
        queries_path=queries_file,
        labels_path=labels_file,
        cache_path=cache_file,
        easy_count=1,
    )

    assert "combined" in res
    assert "easy" in res
    assert "hard" in res
    assert res["combined"]["total_queries"] == 2
    assert res["easy"]["total_queries"] == 1
    assert res["hard"]["total_queries"] == 1

    comb = res["combined"]
    assert "hybrid_rrf" in comb
    assert "default_reranker" in comb
    assert "paired_bootstrap_test" in comb
    assert "ndcg_at_10" in comb["default_reranker"]["job_level"]
    assert "p5_strict" in comb["default_reranker"]["job_level"]
    assert comb["default_reranker"]["job_level"]["ndcg_at_10"] > 0.0


