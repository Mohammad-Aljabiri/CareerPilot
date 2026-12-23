"""Unit tests for eval.cv_benchmark and the synthetic CV dataset (offline, mocked store)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from careerpilot.cv_matcher import CVMatcher, CVMatchReport, SkillGapAnalysis, extract_skills
from careerpilot.cv_parser import CandidateProfile
from eval.cv_benchmark import (
    SYNTHETIC_CVS_PATH,
    aggregate_cv_evaluations,
    compute_skill_prf,
    evaluate_cv_benchmark,
    evaluate_cv_match_result,
    load_synthetic_cvs,
)


def test_synthetic_cvs_dataset_schema_and_skills() -> None:
    """Verify eval/data/synthetic_cvs.jsonl has valid CVs with level labels across all tracks."""
    cvs = load_synthetic_cvs(SYNTHETIC_CVS_PATH)
    assert len(cvs) == 25

    required_fields = {
        "cv_id",
        "track",
        "experience_level",
        "cv_text",
        "expected_role_keywords",
        "expected_skills",
        "forbidden_role_bias",
    }
    tracks = set()
    for cv in cvs:
        assert required_fields.issubset(cv.keys())
        assert isinstance(cv["cv_text"], str) and len(cv["cv_text"]) > 50
        assert isinstance(cv["expected_role_keywords"], list) and len(cv["expected_role_keywords"]) >= 1
        assert isinstance(cv["expected_skills"], list)
        assert isinstance(cv["forbidden_role_bias"], list)
        tracks.add(cv["track"])
        assert extract_skills(cv["cv_text"]) == sorted(cv["expected_skills"]), (
            f"Skill mismatch for {cv['cv_id']}"
        )

    expected_tracks = {
        "AI/ML Engineer",
        "Data Scientist",
        "Backend Python",
        "Frontend React",
        "DevOps/Cloud",
        "Data Engineer",
        "QA",
        "Security",
        "Product/Non-tech",
    }
    assert expected_tracks.issubset(tracks)


def test_compute_skill_prf_cases() -> None:
    """Verify precision, recall, and F1 edge cases."""
    assert compute_skill_prf(["Python", "Docker"], ["python", "docker"]) == (1.0, 1.0, 1.0)
    assert compute_skill_prf([], []) == (1.0, 1.0, 1.0)
    assert compute_skill_prf(["Python"], []) == (0.0, 0.0, 0.0)
    assert compute_skill_prf([], ["Python"]) == (0.0, 0.0, 0.0)

    p, r, f1 = compute_skill_prf(["Python", "Docker", "AWS"], ["Python", "SQL"])
    assert p == pytest.approx(1.0 / 3.0)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(0.4)


def test_evaluate_cv_match_result_and_aggregation() -> None:
    """Verify role_hit@5, zero_skill_leak_rate, and forbidden_bias_rate calculations."""
    backend_cv = {
        "cv_id": "cv_be",
        "track": "Backend Python",
        "expected_role_keywords": ["backend", "python"],
        "expected_skills": ["Python", "FastAPI", "Docker"],
        "forbidden_role_bias": ["machine learning engineer", "ai engineer", "software engineer ai"],
    }
    backend_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            summary="Backend engineer",
            technical_skills=["Python", "FastAPI"],
            tools_and_frameworks=["Docker"],
            target_roles=["Backend Engineer"],
        ),
        total_jobs_evaluated=3,
        top_matches=[
            SkillGapAnalysis(
                job_id="j1",
                title="Senior Backend Python Engineer",
                company_name="Acme",
                location="Remote",
                job_posting_url="https://example.com/j1",
                match_score=0.9,
                fit_percentage=100.0,
                matched_skills=["Python", "FastAPI", "Docker"],
                missing_skills=[],
                required_skills=["Python", "FastAPI", "Docker"],
            ),
            SkillGapAnalysis(
                job_id="j2",
                title="Office Coordinator",
                company_name="AdminCo",
                location="Remote",
                job_posting_url="https://example.com/j2",
                match_score=0.2,
                fit_percentage=0.0,
                matched_skills=[],
                missing_skills=[],
                required_skills=[],
            ),
        ],
    )
    res_be = evaluate_cv_match_result(backend_cv, backend_report, match_query="Role: Backend Engineer")
    assert res_be["role_hit"] is True
    assert res_be["skill_f1"] == 1.0
    assert res_be["zero_skill_top5_count"] == 1
    assert res_be["zero_skill_leak_count"] == 0
    assert res_be["forbidden_bias_triggered"] is False

    # Case 2: non-AI CV triggers forbidden role bias + zero-skill leak
    qa_cv = {
        "cv_id": "cv_qa",
        "track": "QA",
        "expected_role_keywords": ["qa", "test"],
        "expected_skills": ["Python", "SQL"],
        "forbidden_role_bias": ["machine learning engineer", "ai engineer"],
    }
    qa_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            summary="QA engineer",
            technical_skills=["Python", "SQL"],
            tools_and_frameworks=[],
            target_roles=["QA Engineer"],
        ),
        total_jobs_evaluated=2,
        top_matches=[
            SkillGapAnalysis(
                job_id="j3",
                title="Machine Learning Engineer",
                company_name="BiasAI",
                location="Remote",
                job_posting_url="https://example.com/j3",
                match_score=0.8,
                fit_percentage=50.0,
                matched_skills=["Python"],
                missing_skills=["PyTorch"],
                required_skills=["Python", "PyTorch"],
            ),
            SkillGapAnalysis(
                job_id="j4",
                title="General Operations Assistant",
                company_name="LeakCo",
                location="Remote",
                job_posting_url="https://example.com/j4",
                match_score=0.3,
                fit_percentage=25.0,
                matched_skills=[],
                missing_skills=[],
                required_skills=[],
            ),
        ],
    )
    res_qa = evaluate_cv_match_result(qa_cv, qa_report, match_query="Role: QA Engineer")
    assert res_qa["role_hit"] is False
    assert res_qa["zero_skill_top5_count"] == 1
    assert res_qa["zero_skill_leak_count"] == 1
    assert res_qa["forbidden_bias_triggered"] is True

    agg = aggregate_cv_evaluations([res_be, res_qa], [100.0, 200.0], reranker_enabled=True)
    assert agg["evaluated"] is True
    assert agg["num_cvs"] == 2
    assert agg["role_hit_at_5"] == 0.5
    assert agg["mean_skill_f1"] == 1.0
    assert agg["zero_skill_leak_rate"] == 0.5
    assert agg["forbidden_bias_rate"] == 0.5
    assert agg["seniority_mismatch_at_5"] == 0.0
    assert agg["mean_latency_ms"] == 150.0
    assert agg["reranker_enabled"] is True

    # Case 3: entry-level CV tracks Seniority Mismatch@5
    entry_cv = {
        "cv_id": "cv_entry",
        "track": "AI/ML Engineer",
        "experience_level": "Entry level",
        "expected_role_keywords": ["ai engineer"],
        "expected_skills": ["Python"],
        "forbidden_role_bias": [],
    }
    entry_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            summary="Junior AI engineer",
            technical_skills=["Python"],
            experience_level="Entry level",
            target_roles=["AI Engineer"],
        ),
        total_jobs_evaluated=2,
        top_matches=[
            SkillGapAnalysis(
                job_id="j5",
                title="Junior AI Engineer",
                company_name="StartAI",
                location="Remote",
                job_posting_url="https://example.com/j5",
                experience_level="Entry level",
                match_score=0.9,
                fit_percentage=33.3,
                required_count=1,
                seniority_match="match",
                matched_skills=["Python"],
                missing_skills=[],
                required_skills=["Python"],
            ),
            SkillGapAnalysis(
                job_id="j6",
                title="Senior AI Engineer",
                company_name="BigAI",
                location="Remote",
                job_posting_url="https://example.com/j6",
                experience_level="Mid-Senior level",
                match_score=0.5,
                fit_percentage=33.3,
                required_count=1,
                seniority_match="stretch",
                matched_skills=["Python"],
                missing_skills=[],
                required_skills=["Python"],
            ),
        ],
    )
    res_entry = evaluate_cv_match_result(entry_cv, entry_report)
    assert res_entry["is_entry_level"] is True
    assert res_entry["seniority_mismatch_count"] == 1
    assert res_entry["seniority_mismatch_slots"] == 2
    agg_entry = aggregate_cv_evaluations([res_be, res_entry], [100.0, 150.0], reranker_enabled=True)
    assert agg_entry["entry_level_cvs_count"] == 1
    assert agg_entry["seniority_mismatch_count"] == 1
    assert agg_entry["seniority_mismatch_total_slots"] == 2
    assert agg_entry["seniority_mismatch_at_5"] == 0.5


def test_evaluate_cv_benchmark_mocked_production_parity_and_ablation() -> None:
    """Verify evaluate_cv_benchmark runs end-to-end offline using mocked retriever/matcher."""
    cvs = [
        {
            "cv_id": "cv_1",
            "track": "Backend Python",
            "cv_text": "Jordan Dev\nBackend Engineer\nSkills: Python, FastAPI, Docker.",
            "expected_role_keywords": ["backend", "python"],
            "expected_skills": ["Python", "FastAPI", "Docker"],
            "forbidden_role_bias": ["machine learning engineer", "ai engineer"],
        },
        {
            "cv_id": "cv_2",
            "track": "Frontend React",
            "cv_text": "Sam UI\nFrontend Developer\nSkills: React, TypeScript, Next.js.",
            "expected_role_keywords": ["frontend", "react"],
            "expected_skills": ["JavaScript", "Next.js", "React", "TypeScript"],
            "forbidden_role_bias": ["machine learning engineer", "ai engineer"],
        },
    ]

    mock_store = MagicMock()
    mock_store.search_hybrid.side_effect = [
        [
            SimpleNamespace(
                score=0.88,
                payload={
                    "chunk_id": "job_be_0",
                    "job_id": "job_be",
                    "title": "Senior Backend Python Engineer",
                    "company_name": "ApiCorp",
                    "location": "Remote",
                    "remote_allowed": True,
                    "section_type": "requirements",
                    "content": "Requires Python, FastAPI, Docker.",
                },
            )
        ],
        [
            SimpleNamespace(
                score=0.88,
                payload={
                    "chunk_id": "job_be_0",
                    "job_id": "job_be",
                    "title": "Senior Backend Python Engineer",
                    "company_name": "ApiCorp",
                    "location": "Remote",
                    "remote_allowed": True,
                    "section_type": "requirements",
                    "content": "Requires Python, FastAPI, Docker.",
                },
            )
        ],
        [
            SimpleNamespace(
                score=0.91,
                payload={
                    "chunk_id": "job_fe_0",
                    "job_id": "job_fe",
                    "title": "Frontend React Developer",
                    "company_name": "WebCorp",
                    "location": "Remote",
                    "remote_allowed": True,
                    "section_type": "requirements",
                    "content": "Requires React, TypeScript, Next.js.",
                },
            )
        ],
    ]
    mock_store.get_chunks_by_job_ids.return_value = {}

    mock_embedder = MagicMock()
    mock_embedder.device = "cpu"
    mock_embedder.embed_query.return_value = ([0.1] * 4, {1: 1.0})

    mock_reranker = MagicMock()
    mock_reranker.device = "cpu"
    mock_reranker.dtype = "torch.float32"
    mock_reranker.max_length = 384
    mock_reranker.rerank.side_effect = lambda query, candidate_chunks, top_k=5, max_chunks_per_job=1: [
        {**c, "rerank_score": 3.0} for c in candidate_chunks[:top_k]
    ]

    mock_retriever = MagicMock()
    mock_retriever.vector_store = mock_store
    mock_retriever.embedder = mock_embedder
    mock_retriever.reranker = mock_reranker

    import json
    from unittest.mock import patch

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.generate_json.side_effect = [
        # Warmup (cv_1)
        json.dumps(
            {
                "candidate_name": "Jordan Dev",
                "technical_skills": ["Python", "FastAPI"],
                "tools_and_frameworks": ["Docker"],
                "experience_level": "Mid-Senior level",
                "target_roles": ["Backend Engineer"],
            }
        ),
        # cv_1
        json.dumps(
            {
                "candidate_name": "Jordan Dev",
                "technical_skills": ["Python", "FastAPI"],
                "tools_and_frameworks": ["Docker"],
                "experience_level": "Mid-Senior level",
                "target_roles": ["Backend Engineer"],
            }
        ),
        # cv_2
        json.dumps(
            {
                "candidate_name": "Sam UI",
                "technical_skills": ["JavaScript", "Next.js", "React", "TypeScript"],
                "tools_and_frameworks": [],
                "experience_level": "Mid-Senior level",
                "target_roles": ["Frontend Developer"],
            }
        ),
    ]

    with patch("careerpilot.gemini_synthesizer.GeminiSynthesizer", return_value=mock_synth):
        res_with_rerank = evaluate_cv_benchmark(
            cvs=cvs,
            retriever=mock_retriever,
            use_reranker=True,
            top_k=5,
            warmup=True,
        )
    assert res_with_rerank["evaluated"] is True
    assert res_with_rerank["num_cvs"] == 2
    assert res_with_rerank["role_hit_at_5"] == 1.0
    assert res_with_rerank["mean_skill_f1"] == 1.0
    assert res_with_rerank["zero_skill_leak_rate"] == 0.0
    assert res_with_rerank["forbidden_bias_rate"] == 0.0
    assert res_with_rerank["reranker_enabled"] is True
    assert res_with_rerank["reranker_max_length"] == 384
    assert mock_reranker.rerank.call_count == 3  # 1 warmup + 2 evaluated CVs

    # Also verify optional no-reranker ablation mode
    mock_synth_no_rerank = MagicMock()
    mock_synth_no_rerank.is_configured = True
    mock_synth_no_rerank.generate_json.side_effect = [
        json.dumps(
            {
                "candidate_name": "Jordan Dev",
                "technical_skills": ["Python", "FastAPI"],
                "tools_and_frameworks": ["Docker"],
                "experience_level": "Mid-Senior level",
                "target_roles": ["Backend Engineer"],
            }
        ),
        json.dumps(
            {
                "candidate_name": "Sam UI",
                "technical_skills": ["JavaScript", "Next.js", "React", "TypeScript"],
                "tools_and_frameworks": [],
                "experience_level": "Mid-Senior level",
                "target_roles": ["Frontend Developer"],
            }
        ),
    ]
    matcher_no_rerank = CVMatcher(
        vector_store=mock_store,
        embedder=mock_embedder,
        reranker=None,
        synthesizer=mock_synth_no_rerank,
        offline=False,
    )
    mock_store.search_hybrid.side_effect = [
        [
            SimpleNamespace(
                score=0.88,
                payload={
                    "chunk_id": "job_be_0",
                    "job_id": "job_be",
                    "title": "Senior Backend Python Engineer",
                    "company_name": "ApiCorp",
                    "location": "Remote",
                    "remote_allowed": True,
                    "section_type": "requirements",
                    "content": "Requires Python, FastAPI, Docker.",
                },
            )
        ],
        [
            SimpleNamespace(
                score=0.91,
                payload={
                    "chunk_id": "job_fe_0",
                    "job_id": "job_fe",
                    "title": "Frontend React Developer",
                    "company_name": "WebCorp",
                    "location": "Remote",
                    "remote_allowed": True,
                    "section_type": "requirements",
                    "content": "Requires React, TypeScript, Next.js.",
                },
            )
        ],
    ]
    res_no_rerank = evaluate_cv_benchmark(
        cvs=cvs,
        matcher=matcher_no_rerank,
        warmup=False,
    )
    assert res_no_rerank["reranker_enabled"] is False
    assert res_no_rerank["role_hit_at_5"] == 1.0
