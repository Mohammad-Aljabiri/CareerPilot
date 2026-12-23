"""Tests for CareerPilot API endpoints and schemas."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from careerpilot.api import (
    CVMatchRequest,
    SampleRequest,
    SearchRequest,
    UnifiedQueryRequest,
    get_evaluation_summary,
    get_sample,
    health_check,
    match_cv_endpoint,
    post_sample,
    route_and_execute_query,
    search_jobs,
    upload_and_match_cv_endpoint,
)
from careerpilot.cv_matcher import CVMatchReport, SkillGapAnalysis
from careerpilot.cv_parser import CandidateProfile
from careerpilot.retriever import RetrievalResponse, SourceCitation
from careerpilot.router import QueryIntent


def test_health_check_endpoint() -> None:
    """Verify health check returns valid dictionary and operational status."""
    data = health_check()
    assert data["status"] == "healthy"
    assert data["service"] == "CareerPilot"
    assert data["version"] == "0.1.0"


def test_get_sample_endpoint() -> None:
    """Verify sample GET endpoint returns expected greeting."""
    data = get_sample()
    assert data["status"] == "success"
    assert "CareerPilot" in data["echo"]


def test_post_sample_endpoint() -> None:
    """Verify sample POST endpoint echoes submitted message."""
    payload = SampleRequest(message="template verification")
    data = post_sample(payload)
    assert data["status"] == "success"
    assert data["echo"] == "template verification"


def test_sample_request_validation() -> None:
    """Verify SampleRequest rejects malformed payloads missing required fields."""
    with pytest.raises(ValidationError):
        SampleRequest.model_validate({})


def test_search_request_validation() -> None:
    """Verify SearchRequest schema validation and bounds."""
    req = SearchRequest(query="AI Engineer", top_k=10, prefetch_limit=30, remote_allowed=True)
    assert req.query == "AI Engineer"
    assert req.top_k == 10
    assert req.remote_allowed is True

    # Too short query
    with pytest.raises(ValidationError):
        SearchRequest(query="a")


def test_unified_query_request_validation() -> None:
    """Verify UnifiedQueryRequest schema defaults and constraints."""
    req = UnifiedQueryRequest(query="how many jobs mention Docker?")
    assert req.has_file_attachment is False
    assert req.top_k == 5

    with pytest.raises(ValidationError):
        UnifiedQueryRequest(query="")


def test_api_query_counting_route():
    """Verify route_and_execute_query dispatches tool calls to Pandas Analytics Engine."""
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [{"name": "count_jobs", "args": {"skills": ["Python"]}}],
        "raw_text": None,
    }
    with patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth):
        req = UnifiedQueryRequest(query="how many jobs mention Python?")
        res = route_and_execute_query(req)
        assert res.mode == "online"
        assert res.intent == QueryIntent.COUNTING_ANALYTICS
        assert res.target_engine == "PandasAnalyticsEngine"
        assert res.filters_applied is True
        assert res.tool_calls == [
            {"name": "count_jobs", "args": {"locations": [], "roles": [], "skills": ["Python"]}}
        ]
        assert "Python" in res.summary


def test_api_query_cv_route():
    """Verify route_and_execute_query dispatches match_cv tool call to CVMatcher."""
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [{"name": "match_cv", "args": {"has_resume_text": True}}],
        "raw_text": None,
    }
    req = UnifiedQueryRequest(query="here is my resume: Senior Python engineer with FastAPI and Docker")
    with (
        patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth),
        patch("careerpilot.api.get_cv_matcher") as mock_get_matcher,
    ):
        mock_matcher = MagicMock()
        mock_matcher.match_cv.return_value = MagicMock(top_matches=[], mode="online", offline_reason=None)
        mock_get_matcher.return_value = mock_matcher

        res = route_and_execute_query(req)
        assert res.intent == QueryIntent.CV_MATCHING
        assert res.target_engine == "CVMatcher"
        assert res.mode == "online"


def test_api_query_semantic_route_with_synthesis():
    """Verify route_and_execute_query handles qualitative query with Gemini synthesis."""
    mock_retrieval = RetrievalResponse(
        query="What do ML internships look for?",
        total_candidates=1,
        citations=[
            SourceCitation(
                chunk_id="c1",
                job_id="j1",
                title="Machine Learning Intern",
                company_name="DeepMind",
                location="Remote",
                job_posting_url="https://www.linkedin.com/jobs/view/j1",
                content="Requires Python, PyTorch, and linear algebra.",
            )
        ],
        grounded_context="[1] Machine Learning Intern at DeepMind\nRequires Python, PyTorch.",
    )

    with (
        patch("careerpilot.api.get_retriever") as mock_get_retriever,
        patch("careerpilot.api.get_gemini_synthesizer") as mock_get_synth,
    ):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_retrieval
        mock_get_retriever.return_value = mock_retriever

        mock_synth = MagicMock()
        mock_synth.is_configured = True
        mock_synth.call_with_tools.return_value = {
            "function_calls": [{"name": "search_jobs", "args": {}}],
            "raw_text": None,
        }
        mock_synth.synthesize_response.return_value = "ML internships require Python and PyTorch [1]."
        mock_get_synth.return_value = mock_synth

        req = UnifiedQueryRequest(query="What do ML internships look for?")
        res = route_and_execute_query(req)

        assert res.intent == QueryIntent.SEMANTIC_RETRIEVAL
        assert res.mode == "online"
        assert "Python and PyTorch [1]" in res.summary
        assert len(res.citations) == 1


def test_api_search_endpoint_mocked():
    """Verify search_jobs endpoint executes and returns structured citations."""
    mock_response = RetrievalResponse(
        query="ML Engineer",
        total_candidates=1,
        citations=[
            SourceCitation(
                chunk_id="chunk_test",
                job_id="123",
                title="ML Engineer",
                company_name="AI Labs",
                location="San Francisco, CA",
                job_posting_url="https://www.linkedin.com/jobs/view/123",
                content="Requires PyTorch and LLMs.",
                hybrid_score=0.9,
                rerank_score=3.5,
            )
        ],
        grounded_context="[1] ML Engineer at AI Labs\nURL: https://www.linkedin.com/jobs/view/123\nRequires PyTorch and LLMs.",
    )

    with patch("careerpilot.api.get_retriever") as mock_get_retriever:
        mock_retriever_instance = MagicMock()
        mock_retriever_instance.retrieve.return_value = mock_response
        mock_get_retriever.return_value = mock_retriever_instance

        req = SearchRequest(query="ML Engineer", top_k=3)
        res = search_jobs(req)
        assert res.total_candidates == 1
        assert len(res.citations) == 1
        assert res.citations[0].job_id == "123"
        assert "linkedin.com" in res.citations[0].job_posting_url


def test_cv_match_endpoint_mocked():
    """Verify match_cv_endpoint correctly delegates to CVMatcher and returns report."""
    mock_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            candidate_name="Alex River",
            summary="ML Engineer",
            technical_skills=["Python", "PyTorch"],
            tools_and_frameworks=["Docker", "AWS"],
            years_of_experience=4.0,
            experience_level="Mid-Senior level",
            target_roles=["AI Engineer"],
        ),
        total_jobs_evaluated=1,
        top_matches=[
            SkillGapAnalysis(
                job_id="999",
                title="Lead AI Engineer",
                company_name="TechCorp",
                location="Remote",
                job_posting_url="https://www.linkedin.com/jobs/view/999",
                work_type="Full-time",
                remote_allowed=True,
                experience_level="Mid-Senior level",
                match_score=0.95,
                fit_percentage=60.0,
                fit_display_pct=75.0,
                required_count=4,
                seniority_match="stretch",
                matched_skills=["Python", "PyTorch", "Docker"],
                missing_skills=["Kubernetes"],
                required_skills=["Python", "PyTorch", "Docker", "Kubernetes"],
                section_snippet="Seeking senior ML practitioner...",
                recommendations=["Acquire experience in Kubernetes."],
            )
        ],
        common_missing_skills=[("Kubernetes", 1)],
    )

    with patch("careerpilot.api.get_cv_matcher") as mock_get_matcher:
        mock_matcher = MagicMock()
        mock_matcher.match_cv.return_value = mock_report
        mock_get_matcher.return_value = mock_matcher

        req = CVMatchRequest(text="Experienced ML Engineer with Python and PyTorch", top_k=3)
        res = match_cv_endpoint(req)
        assert res.total_jobs_evaluated == 1
        assert len(res.top_matches) == 1
        assert res.top_matches[0].fit_percentage == 60.0
        assert res.top_matches[0].fit_display_pct == 75.0
        assert res.top_matches[0].required_count == 4
        assert res.top_matches[0].seniority_match == "stretch"
        assert "Kubernetes" in res.top_matches[0].missing_skills


def test_cv_upload_endpoint_mocked():
    """Verify upload_and_match_cv_endpoint parses upload and triggers CV matching."""
    mock_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            summary="Data Scientist",
            technical_skills=["Python", "SQL"],
        ),
        total_jobs_evaluated=1,
        top_matches=[],
        common_missing_skills=[],
    )

    mock_file = MagicMock()
    mock_file.file.read.return_value = b"Data Scientist with Python and SQL background"
    mock_file.filename = "resume.txt"

    with patch("careerpilot.api.get_cv_matcher") as mock_get_matcher:
        mock_matcher = MagicMock()
        mock_matcher.match_cv.return_value = mock_report
        mock_get_matcher.return_value = mock_matcher

        res = upload_and_match_cv_endpoint(file=mock_file, top_k=5)
        assert res.candidate_profile.summary == "Data Scientist"
        mock_matcher.match_cv.assert_called_once()


def test_eval_summary_endpoint():
    """Verify get_evaluation_summary returns ablation benchmark structure and cv_benchmark from eval/results.json."""
    summary = get_evaluation_summary()
    assert "timestamp" in summary
    assert "retrieval_benchmark" in summary
    assert "cv_benchmark" in summary
    assert "ablation_table" in summary
    assert len(summary["ablation_table"]) >= 4
    rb = summary["retrieval_benchmark"]
    assert "mean_recall_at_5" not in rb
    assert "mean_recall_at_20_strict" in rb
    assert "mean_recall_at_20_lenient" in rb
    assert isinstance(summary["cv_benchmark"].get("evaluated"), bool)


def test_eval_summary_endpoint_preserves_populated_cv_benchmark(tmp_path, monkeypatch):
    """Verify /api/v1/eval/summary reads populated cv_benchmark directly without hardcoding evaluated=False."""
    import json
    from pathlib import Path

    fake_root = tmp_path / "repo"
    fake_eval_dir = fake_root / "eval"
    fake_eval_dir.mkdir(parents=True)
    fake_api_file = fake_root / "careerpilot" / "api.py"
    fake_api_file.parent.mkdir(parents=True)
    fake_api_file.write_text("# dummy", encoding="utf-8")

    populated_results = {
        "timestamp": "2026-12-15 21:00:00 UTC",
        "total_queries": 90,
        "runtime_config": {
            "rrf_sparse_weight": 3.0,
            "rrf_dense_weight": 1.0,
            "rerank_max_length": 384,
            "rerank_dtype": "torch.float32",
            "device": "cuda",
        },
        "ablation_table": [
            {
                "system_name": "hybrid_reranker",
                "strict_queries_evaluated": 86,
                "mean_p5_lenient": 0.88,
                "mean_p5_strict": 0.45,
                "mean_recall_at_20_lenient": 0.18,
                "mean_recall_at_20_strict": 0.30,
                "mean_mrr_strict": 0.68,
                "ndcg_at_10": 0.60,
            }
        ],
        "cv_benchmark": {
            "evaluated": True,
            "status": "evaluated",
            "num_cvs": 20,
            "role_hit_at_5": 0.95,
            "mean_skill_precision": 1.0,
            "mean_skill_recall": 1.0,
            "mean_skill_f1": 1.0,
            "zero_skill_leak_rate": 0.0,
            "forbidden_bias_rate": 0.0,
            "mean_latency_ms": 185.2,
            "reranker_enabled": True,
        },
    }
    (fake_eval_dir / "results.json").write_text(json.dumps(populated_results), encoding="utf-8")

    import careerpilot.api as api_mod

    monkeypatch.setattr(api_mod, "__file__", str(fake_api_file))
    summary = api_mod.get_evaluation_summary()

    cv = summary["cv_benchmark"]
    assert cv["evaluated"] is True
    assert cv["status"] == "evaluated"
    assert "pending_re_evaluation" not in cv
    assert cv["num_cvs"] == 20
    assert cv["role_hit_at_5"] == 0.95
    assert cv["mean_skill_f1"] == 1.0
    assert cv["zero_skill_leak_rate"] == 0.0
    assert cv["forbidden_bias_rate"] == 0.0
    assert cv["mean_latency_ms"] == 185.2
    assert summary["runtime_config"]["rerank_max_length"] == 384

    # When cv_benchmark is absent, fallback reports evaluated=False
    (fake_eval_dir / "results.json").write_text(json.dumps({"total_queries": 90}), encoding="utf-8")
    fallback_summary = api_mod.get_evaluation_summary()
    assert fallback_summary["cv_benchmark"]["evaluated"] is False
    assert fallback_summary["cv_benchmark"]["status"] == "not_evaluated"
    assert Path(api_mod.__file__) == fake_api_file


def test_api_query_cv_route_returns_full_report_payload():
    """Verify pasted CV text in unified /query returns full CVMatchReport fields for Chat SkillsGapVisualizer."""
    mock_report = CVMatchReport(
        candidate_profile=CandidateProfile(
            candidate_name="Taylor Swift-Coder",
            summary="Python Backend Engineer",
            technical_skills=["Python", "FastAPI"],
            tools_and_frameworks=["Docker"],
            years_of_experience=4.0,
            experience_level="Mid-Senior level",
            target_roles=["Backend Engineer"],
        ),
        total_jobs_evaluated=1,
        top_matches=[
            SkillGapAnalysis(
                job_id="101",
                title="Senior Python Engineer",
                company_name="Acme",
                location="Remote",
                job_posting_url="https://www.linkedin.com/jobs/view/101",
                match_score=0.91,
                fit_percentage=66.7,
                matched_skills=["Python", "FastAPI"],
                missing_skills=["Kubernetes"],
                required_skills=["Python", "FastAPI", "Kubernetes"],
            )
        ],
        common_missing_skills=[("Kubernetes", 1)],
    )
    req = UnifiedQueryRequest(query="Here is my resume: Python, FastAPI, Docker, 4 years experience")
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [{"name": "match_cv", "args": {"has_resume_text": True}}],
        "raw_text": None,
    }
    with (
        patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth),
        patch("careerpilot.api.get_cv_matcher") as mock_get_matcher,
    ):
        mock_matcher = MagicMock()
        mock_matcher.match_cv.return_value = mock_report
        mock_get_matcher.return_value = mock_matcher

        res = route_and_execute_query(req)
        assert res.intent == QueryIntent.CV_MATCHING
        assert "candidate_profile" in res.data
        assert "top_matches" in res.data
        assert "common_missing_skills" in res.data
        assert len(res.data["top_matches"]) == 1


def test_cv_upload_rejects_docx():
    """Verify .docx uploads are rejected cleanly with HTTP 400."""
    mock_file = MagicMock()
    mock_file.filename = "resume.docx"
    mock_file.file = io.BytesIO(b"PK\x03\x04fake-docx")
    with pytest.raises(HTTPException) as exc_info:
        upload_and_match_cv_endpoint(file=mock_file, top_k=5)
    assert exc_info.value.status_code == 400
    assert ".docx" in exc_info.value.detail


def test_cv_upload_rejects_oversized_file(monkeypatch):
    """Verify uploads exceeding MAX_CV_UPLOAD_MB are rejected with HTTP 413."""
    monkeypatch.setenv("MAX_CV_UPLOAD_MB", "1")
    mock_file = MagicMock()
    mock_file.filename = "resume.txt"
    mock_file.file = io.BytesIO(b"a" * (1024 * 1024 + 10))
    with pytest.raises(HTTPException) as exc_info:
        upload_and_match_cv_endpoint(file=mock_file, top_k=5)
    assert exc_info.value.status_code == 413


def test_health_check_exposes_qdrant_counts_and_fallback(monkeypatch):
    """Verify /health returns live Qdrant job/chunk counts and falls back safely if unreachable."""
    import careerpilot.api as api_mod

    monkeypatch.setattr(api_mod, "_health_counts_cache", None)
    monkeypatch.setattr(api_mod, "_health_counts_expires_at", 0.0)

    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_store.count.return_value = 35963
    mock_store.get_all_job_ids.return_value = {f"j{i}" for i in range(6804)}

    mock_retriever = MagicMock()
    mock_retriever._vector_store = mock_store
    monkeypatch.setattr(api_mod, "_retriever", mock_retriever)

    live_health = health_check()
    assert live_health["status"] == "healthy"
    assert live_health["indexed_jobs"] == 6804
    assert live_health["indexed_chunks"] == 35963
    assert live_health["mode"] in ("online", "offline")
    assert isinstance(live_health["llm_configured"], bool)
    assert live_health["offline_mode"] == (live_health["mode"] == "offline")

    # Simulate unreachable Qdrant
    monkeypatch.setattr(api_mod, "_health_counts_cache", None)
    monkeypatch.setattr(api_mod, "_health_counts_expires_at", 0.0)
    mock_store.collection_exists.side_effect = OSError("connection refused")

    fallback_health = health_check()
    assert fallback_health["status"] == "healthy"
    assert fallback_health["indexed_chunks"] is None
    assert isinstance(fallback_health["indexed_jobs"], int)


def test_api_query_cv_route_forwards_filters():
    """Verify /api/v1/query forwards explicit location, remote_allowed, and experience_level to CVMatcher."""
    req = UnifiedQueryRequest(
        query="here is my resume: Python engineer with FastAPI and Docker",
        location="San Francisco",
        remote_allowed=True,
        experience_level="Mid-Senior level",
        top_k=7,
    )
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [{"name": "match_cv", "args": {"has_resume_text": True}}],
        "raw_text": None,
    }
    with (
        patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth),
        patch("careerpilot.api.get_cv_matcher") as mock_get_matcher,
    ):
        mock_matcher = MagicMock()
        mock_matcher.match_cv.return_value = MagicMock(top_matches=[], mode="online", offline_reason=None)
        mock_get_matcher.return_value = mock_matcher

        res = route_and_execute_query(req)
        assert res.intent == QueryIntent.CV_MATCHING
        assert res.filters_applied is True
        mock_matcher.match_cv.assert_called_once_with(
            cv_source=req.query,
            top_k=7,
            location="San Francisco",
            remote_allowed=True,
            experience_level="Mid-Senior level",
        )


def test_cv_match_request_defaults_and_reranker_wiring():
    """Verify CVMatchRequest does not restrict section_filter and get_cv_matcher wires reranker."""
    import careerpilot.api as api_mod

    req = CVMatchRequest(text="Experienced backend developer with Python and SQL")
    assert req.section_filter is None

    mock_retriever = MagicMock()
    with (
        patch.object(api_mod, "_cv_matcher", None),
        patch("careerpilot.api.get_retriever", return_value=mock_retriever),
        patch("careerpilot.api.get_gemini_synthesizer", return_value=MagicMock()),
    ):
        matcher = api_mod.get_cv_matcher()
        assert matcher.vector_store is mock_retriever.vector_store
        assert matcher.embedder is mock_retriever.embedder
        assert matcher.reranker is mock_retriever.reranker
        assert matcher._synthesizer is not None


def test_api_query_compound_analytics_and_qualitative_comparison():
    """Verify /api/v1/query dispatches tool calls for compound analytics and qualitative comparisons."""
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [
            {
                "name": "count_jobs",
                "args": {"skills": ["Python"], "remote_allowed": True, "location": "Austin"},
            }
        ],
        "raw_text": None,
    }
    with patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth):
        req = UnifiedQueryRequest(query="How many remote Python jobs in Austin?")
        res = route_and_execute_query(req)
        assert res.intent == QueryIntent.COUNTING_ANALYTICS
        assert res.target_engine == "PandasAnalyticsEngine"
        assert res.data["filters"]["skills"] == ["Python"]
        assert res.data["filters"]["remote_allowed"] is True
        assert res.data["filters"]["location"] == "Austin"
        assert res.data["plan"]["analytics_op"] == "count"
        assert "Austin" in res.summary
        assert "Python" in res.summary

    # Qualitative comparison routes to HybridRAGRetriever instead of Pandas
    mock_retrieval = RetrievalResponse(
        query="Compare responsibilities of ML engineer vs data scientist",
        total_candidates=1,
        citations=[
            SourceCitation(
                chunk_id="c1",
                job_id="j1",
                title="ML Engineer",
                company_name="ExampleAI",
                location="Remote",
                job_posting_url="https://www.linkedin.com/jobs/view/j1",
                content="Builds production ML pipelines.",
            )
        ],
        grounded_context="[1] ML Engineer: Builds production ML pipelines.",
    )
    with (
        patch("careerpilot.api.get_retriever") as mock_get_retriever,
        patch("careerpilot.api.get_gemini_synthesizer") as mock_get_synth,
    ):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_retrieval
        mock_get_retriever.return_value = mock_retriever

        mock_synth2 = MagicMock()
        mock_synth2.is_configured = True
        mock_synth2.call_with_tools.return_value = {
            "function_calls": [{"name": "search_jobs", "args": {}}],
            "raw_text": None,
        }
        mock_synth2.synthesize_response.return_value = "**Takeaway:** ML engineers focus on production pipelines [1]."
        mock_get_synth.return_value = mock_synth2

        cmp_req = UnifiedQueryRequest(query="Compare responsibilities of ML engineer vs data scientist")
        cmp_res = route_and_execute_query(cmp_req)
        assert cmp_res.intent == QueryIntent.SEMANTIC_RETRIEVAL
        assert cmp_res.target_engine == "HybridRAGRetriever"
        assert "production pipelines" in cmp_res.summary


def test_api_offline_skips_inferred_filters_but_keeps_explicit_filters(monkeypatch):
    """Offline /api/v1/query must skip inferred filters while preserving explicit user filters."""
    monkeypatch.setenv("CAREERPILOT_OFFLINE", "1")
    mock_citation = SourceCitation(
        chunk_id="c1",
        job_id="j1",
        title="Backend Engineer",
        company_name="Acme",
        location="Austin, TX",
        job_posting_url="https://www.linkedin.com/jobs/view/j1",
        content="Build scalable Python APIs.",
    )
    retrieval_res = RetrievalResponse(
        query="How many remote senior Python jobs in Seattle?",
        total_candidates=1,
        citations=[mock_citation],
        grounded_context="[1] Backend Engineer: Build scalable Python APIs.",
    )
    with (
        patch("careerpilot.api.get_retriever") as mock_get_retriever,
        patch("careerpilot.api.get_gemini_synthesizer") as mock_get_synth,
    ):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = retrieval_res
        mock_get_retriever.return_value = mock_retriever

        mock_synth = MagicMock()
        mock_synth.is_configured = True
        mock_synth.extract_offline_summary.return_value = "Offline plain summary [1]."
        mock_get_synth.return_value = mock_synth

        # 1. No explicit filters -> zero filters passed (inferred location/remote/exp skipped)
        res_unfiltered = route_and_execute_query(
            UnifiedQueryRequest(query="How many remote senior Python jobs in Seattle?")
        )
        assert res_unfiltered.mode == "offline"
        assert res_unfiltered.offline_reason == "offline_env"
        assert res_unfiltered.filters_applied is False
        assert res_unfiltered.tool_calls == []
        passed_filters = mock_retriever.retrieve.call_args.kwargs["filters"]
        assert passed_filters.location is None
        assert passed_filters.remote_allowed is None
        assert passed_filters.experience_level is None
        mock_synth.call_with_tools.assert_not_called()
        mock_synth.synthesize_response.assert_not_called()

        # 2. Explicit user filters -> preserved even in offline mode
        res_explicit = route_and_execute_query(
            UnifiedQueryRequest(
                query="How many remote senior Python jobs in Seattle?",
                location="Austin",
                remote_allowed=True,
                experience_level="junior",
            )
        )
        assert res_explicit.mode == "offline"
        assert res_explicit.filters_applied is True
        explicit_filters = mock_retriever.retrieve.call_args.kwargs["filters"]
        assert explicit_filters.location == "Austin"
        assert explicit_filters.remote_allowed is True
        assert explicit_filters.experience_level == "Entry level"


def test_api_semantic_retrieval_normalizes_experience_and_relaxes_inferred_filters():
    """Verify Qdrant experience_level normalization and automatic relaxation of inferred filters."""
    mock_citation = SourceCitation(
        chunk_id="c1",
        job_id="j1",
        title="Backend Engineer",
        company_name="Acme",
        location="New York, NY",
        job_posting_url="https://www.linkedin.com/jobs/view/j1",
        content="Build scalable Python APIs.",
    )
    empty_res = RetrievalResponse(
        query="What do senior backend engineers work on in Silicon Valley?",
        total_candidates=0,
        citations=[],
        grounded_context="",
    )
    relaxed_res = RetrievalResponse(
        query="What do senior backend engineers work on in Silicon Valley?",
        total_candidates=1,
        citations=[mock_citation],
        grounded_context="[1] Backend Engineer: Build scalable Python APIs.",
    )

    with (
        patch("careerpilot.api.get_retriever") as mock_get_retriever,
        patch("careerpilot.api.get_gemini_synthesizer") as mock_get_synth,
    ):
        mock_retriever = MagicMock()
        # First call with inferred location="Silicon Valley" returns empty -> retries without inferred filters
        mock_retriever.retrieve.side_effect = [empty_res, relaxed_res]
        mock_get_retriever.return_value = mock_retriever

        mock_synth = MagicMock()
        mock_synth.is_configured = True
        mock_synth.call_with_tools.return_value = {
            "function_calls": [
                {
                    "name": "search_jobs",
                    "args": {"location": "Silicon Valley", "experience_level": "senior"},
                }
            ],
            "raw_text": None,
        }
        mock_synth.synthesize_response.return_value = "**Takeaway:** Backend engineers build APIs [1]."
        mock_get_synth.return_value = mock_synth

        req = UnifiedQueryRequest(query="What do senior backend engineers work on in Silicon Valley?")
        res = route_and_execute_query(req)

        assert res.intent == QueryIntent.SEMANTIC_RETRIEVAL
        assert res.mode == "online"
        assert mock_retriever.retrieve.call_count == 2
        first_filters = mock_retriever.retrieve.call_args_list[0].kwargs["filters"]
        assert first_filters.experience_level == "Mid-Senior level"
        assert first_filters.location == "Silicon Valley"
        second_filters = mock_retriever.retrieve.call_args_list[1].kwargs["filters"]
        assert second_filters.location is None
        assert second_filters.experience_level is None
        assert len(res.citations) == 1

        # Unrecognized experience_level from LLM tool call fails validation -> offline unfiltered fallback
        mock_retriever.retrieve.reset_mock()
        mock_retriever.retrieve.side_effect = [relaxed_res]
        mock_synth.call_with_tools.return_value = {
            "function_calls": [
                {"name": "search_jobs", "args": {"experience_level": "ninja-level"}}
            ],
            "raw_text": None,
        }
        mock_synth.extract_offline_summary.return_value = "Offline fallback [1]."
        res2 = route_and_execute_query(UnifiedQueryRequest(query="What do ninja backend engineers do?"))
        assert res2.intent == QueryIntent.SEMANTIC_RETRIEVAL
        assert res2.mode == "offline"
        assert res2.offline_reason == "invalid_tool_call"
        passed_filters = mock_retriever.retrieve.call_args_list[0].kwargs["filters"]
        assert passed_filters.experience_level is None


def test_api_mixed_analytics_and_search_runs_both():
    """Mixed analytics + search tool calls must run Pandas AND HybridRAGRetriever and return citations."""
    mock_citation = SourceCitation(
        chunk_id="c1",
        job_id="j1",
        title="Remote Python Engineer",
        company_name="Acme",
        location="Remote",
        job_posting_url="https://www.linkedin.com/jobs/view/j1",
        content="Builds FastAPI services and data pipelines in Python.",
    )
    mock_retrieval = RetrievalResponse(
        query="How many remote Python jobs are there and what do they ask for?",
        total_candidates=1,
        citations=[mock_citation],
        grounded_context="[1] Remote Python Engineer: Builds FastAPI services in Python.",
    )
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [
            {"name": "count_jobs", "args": {"skills": ["Python"], "remote_allowed": True}},
            {"name": "search_jobs", "args": {"remote_allowed": True}},
        ],
        "raw_text": None,
    }
    mock_synth.synthesize_response.return_value = (
        "**Takeaway:** Remote Python roles focus on FastAPI services [1]."
    )

    with (
        patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth),
        patch("careerpilot.api.get_retriever") as mock_get_retriever,
    ):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_retrieval
        mock_get_retriever.return_value = mock_retriever

        res = route_and_execute_query(
            UnifiedQueryRequest(query="How many remote Python jobs are there and what do they ask for?")
        )

    assert res.intent == QueryIntent.COUNTING_ANALYTICS
    assert res.target_engine == "PandasAnalyticsEngine + HybridRAGRetriever"
    assert res.data["mixed_tools"] is True
    assert res.data["count"] > 0
    assert len(res.citations) == 1
    assert [tc["name"] for tc in res.tool_calls] == ["count_jobs", "search_jobs"]
    assert "Python" in res.summary
    assert "FastAPI services [1]" in res.summary
    passed_filters = mock_retriever.retrieve.call_args.kwargs["filters"]
    assert passed_filters.remote_allowed is True


def test_api_match_cv_without_attachment_handles_long_question_without_resume():
    """Long match_cv request with no attachment and has_resume_text=False must ask for resume input."""
    long_query = (
        "Could you please carefully evaluate my background and match my resume against open "
        "remote machine learning and backend engineering roles in Austin or New York that "
        "offer strong career growth, collaborative teams, and mentorship opportunities?"
    )
    assert len(long_query.split()) > 25

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": [
            {"name": "match_cv", "args": {"remote_allowed": True, "has_resume_text": False}}
        ],
        "raw_text": None,
    }
    with (
        patch("careerpilot.api.get_gemini_synthesizer", return_value=mock_synth),
        patch("careerpilot.api.get_cv_matcher") as mock_get_matcher,
    ):
        mock_matcher = MagicMock()
        mock_get_matcher.return_value = mock_matcher

        res = route_and_execute_query(UnifiedQueryRequest(query=long_query))

    mock_matcher.match_cv.assert_not_called()
    assert res.intent == QueryIntent.CV_MATCHING
    assert res.data["requires_cv_input"] is True
    assert res.data["matches"] == []
    assert "paste your resume" in res.summary.lower()


def test_api_query_forwards_multiple_locations_offline_and_analytics(monkeypatch):
    """Explicit locations list is preserved offline (match any) and forwarded to analytics tools."""
    monkeypatch.setenv("CAREERPILOT_OFFLINE", "1")
    mock_retrieval = RetrievalResponse(
        query="Python engineer roles",
        total_candidates=0,
        citations=[],
        grounded_context="",
    )
    with patch("careerpilot.api.get_retriever") as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_retrieval
        mock_get_retriever.return_value = mock_retriever

        res = route_and_execute_query(
            UnifiedQueryRequest(
                query="Python engineer roles",
                locations=["Austin", "New York"],
            )
        )
    assert res.mode == "offline"
    assert res.filters_applied is True
    passed = mock_retriever.retrieve.call_args.kwargs["filters"]
    assert passed.locations == ["Austin", "New York"]
    assert passed.location is None
