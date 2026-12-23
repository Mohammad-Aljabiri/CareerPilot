"""Tests for LLM tool-calling TriModalRouter and PandasAnalyticsEngine tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.router import QueryIntent, QueryPlan, ToolCallSpec, TriModalRouter


def _make_router_returning(function_calls: list[dict], *, offline: bool | None = False) -> TriModalRouter:
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": function_calls,
        "raw_text": None,
    }
    return TriModalRouter(synthesizer=mock_synth, offline=offline)


def test_router_attachment_routes_to_cv_matching():
    """Document attachments route to CV_MATCHING without calling Gemini; .docx does not."""
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    router = TriModalRouter(synthesizer=mock_synth, offline=False)

    dec_pdf = router.route("Find matching roles", has_file_attachment=True, file_name="resume.pdf")
    assert dec_pdf.intent == QueryIntent.CV_MATCHING
    assert dec_pdf.target_engine == "CVMatcher"
    assert dec_pdf.confidence == 1.0
    assert dec_pdf.mode == "online"
    mock_synth.call_with_tools.assert_not_called()

    # Offline attachment still routes to CV_MATCHING, marked offline
    dec_offline_pdf = router.route(
        "Find matching roles",
        has_file_attachment=True,
        file_name="resume.pdf",
        synthesizer=GeminiSynthesizer(api_key=""),
    )
    assert dec_offline_pdf.intent == QueryIntent.CV_MATCHING
    assert dec_offline_pdf.mode == "offline"
    assert dec_offline_pdf.offline_reason == "missing_api_key"

    # .docx filename alone does NOT trigger attachment routing
    mock_synth.call_with_tools.return_value = {
        "function_calls": [{"name": "search_jobs", "args": {}}],
        "raw_text": None,
    }
    dec_docx = router.route("Tell me about AI roles", has_file_attachment=False, file_name="resume.docx")
    assert dec_docx.intent == QueryIntent.SEMANTIC_RETRIEVAL
    mock_synth.call_with_tools.assert_called_once()


def test_router_online_tool_calling_routes():
    """Verify online tool calls map cleanly to analytics, CV, and semantic engines."""
    r_count = _make_router_returning([{"name": "count_jobs", "args": {"skills": ["Docker"]}}])
    dec_count = r_count.route("How many jobs require Docker?")
    assert dec_count.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_count.target_engine == "PandasAnalyticsEngine"
    assert dec_count.plan is not None
    assert dec_count.plan.analytics_op == "count"
    assert dec_count.plan.skills == ["Docker"]

    r_sal = _make_router_returning([{"name": "salary_stats", "args": {"roles": ["backend developer"]}}])
    dec_sal = r_sal.route("Average salary for backend developers?")
    assert dec_sal.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_sal.plan is not None and dec_sal.plan.analytics_op == "salary_stats"

    r_cv = _make_router_returning(
        [{"name": "match_cv", "args": {"remote_allowed": True, "has_resume_text": False}}]
    )
    dec_cv = r_cv.route("Match my skills against remote AI roles")
    assert dec_cv.intent == QueryIntent.CV_MATCHING
    assert dec_cv.target_engine == "CVMatcher"
    assert dec_cv.tool_calls[0].args["has_resume_text"] is False
    assert dec_cv.plan is not None and dec_cv.plan.remote_allowed is True

    r_sem = _make_router_returning(
        [{"name": "search_jobs", "args": {"experience_level": "senior", "location": "Austin"}}]
    )
    dec_sem = r_sem.route("What do senior engineers in Austin work on?")
    assert dec_sem.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec_sem.target_engine == "HybridRAGRetriever"
    assert dec_sem.plan is not None
    assert dec_sem.plan.experience_level == "Mid-Senior level"
    assert dec_sem.plan.location == "Austin"

    r_mixed = _make_router_returning(
        [
            {"name": "count_jobs", "args": {"skills": ["Python"], "remote_allowed": True}},
            {"name": "search_jobs", "args": {"remote_allowed": True}},
        ]
    )
    dec_mixed = r_mixed.route("How many remote Python jobs exist and what do they ask for?")
    assert dec_mixed.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_mixed.target_engine == "PandasAnalyticsEngine + HybridRAGRetriever"
    assert [tc.name for tc in dec_mixed.tool_calls] == ["count_jobs", "search_jobs"]


def test_router_offline_and_failure_skip_inferred_filters(monkeypatch):
    """Offline mode, missing API key, HTTP failure, and invalid tool args fall back unfiltered."""
    mock_client = MagicMock()
    synth_configured = GeminiSynthesizer(api_key="fake-key", http_client=mock_client)

    # 1. Explicit offline flag
    monkeypatch.setenv("CAREERPILOT_OFFLINE", "1")
    router = TriModalRouter(synthesizer=synth_configured)
    dec_env = router.route("How many remote Python jobs in Austin?")
    assert dec_env.mode == "offline"
    assert dec_env.offline_reason == "offline_env"
    assert dec_env.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec_env.plan is None
    assert dec_env.tool_calls == []
    mock_client.post.assert_not_called()

    # 2. Missing API key
    monkeypatch.delenv("CAREERPILOT_OFFLINE", raising=False)
    no_key_router = TriModalRouter(synthesizer=GeminiSynthesizer(api_key=""))
    dec_nokey = no_key_router.route("How many jobs mention Docker?")
    assert dec_nokey.mode == "offline"
    assert dec_nokey.offline_reason == "missing_api_key"
    assert dec_nokey.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec_nokey.plan is None

    # 3. Gemini returns empty / HTTP error
    err_resp = MagicMock()
    err_resp.status_code = 500
    err_resp.text = "server error"
    mock_client.post.return_value = err_resp
    dec_err = router.route("How many jobs mention Docker?")
    assert dec_err.mode == "offline"
    assert dec_err.offline_reason == "llm_unavailable"
    assert dec_err.plan is None

    # 4. Gemini returns invalid tool schema / unknown tool
    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"name": "unknown_tool", "args": {}}}]
                }
            }
        ]
    }
    mock_client.post.return_value = bad_resp
    dec_bad = router.route("How many jobs mention Docker?")
    assert dec_bad.mode == "offline"
    assert dec_bad.offline_reason == "invalid_tool_call"
    assert dec_bad.plan is None


def test_pandas_analytics_tools():
    """Verify PandasAnalyticsEngine typed tool execution over cleaned jobs dataset."""
    engine = PandasAnalyticsEngine()

    docker_count = engine.count_skill("Docker")
    assert docker_count > 0
    assert engine.count_skill("Python") >= docker_count

    res_single = engine.run_tool("count_jobs", {"skills": ["Docker"]})
    assert res_single["type"] == "skill_count"
    assert res_single["skill"] == "Docker"
    assert res_single["count"] == docker_count

    res_remote = engine.run_tool("count_jobs", {"remote_allowed": True})
    assert res_remote["type"] == "remote_count"
    assert res_remote["filters"] == {"remote_allowed": True}

    res_sal = engine.run_tool("salary_stats", {"roles": ["AI engineer"], "location": "Austin"})
    assert res_sal["type"] == "salary_stats"
    assert res_sal["location_queried"] == "Austin"
    assert res_sal["stats"]["salary_reported_count"] > 0
    assert res_sal["stats"]["median"] > 100000.0

    res_tools = engine.run_tool("top_skills", {"roles": ["data"], "limit": 5})
    assert res_tools["type"] == "top_skills"
    assert len(res_tools["skills"]) == 5
    top_names = [s["skill"] for s in res_tools["skills"]]
    assert "Python" in top_names and "SQL" in top_names

    res_multi = engine.run_tool("count_jobs", {"skills": ["Docker", "Kubernetes", "AWS"]})
    assert res_multi["type"] == "multi_skill_count"
    assert {s["skill"] for s in res_multi["skills"]} == {"Docker", "Kubernetes", "AWS"}
    assert res_multi["any_match_count"] >= max(s["count"] for s in res_multi["skills"])

    res_cmp = engine.run_tool("compare_skills", {"skills": ["Python", "TypeScript"]})
    assert res_cmp["type"] == "multi_skill_comparison"
    assert "Comparison" in res_cmp["summary"]

    # Raw string queries are no longer parsed inside PandasAnalyticsEngine
    with pytest.raises(TypeError):
        engine.execute_analytics_query("How many jobs mention Docker?")  # type: ignore[arg-type]


def test_pandas_multi_tool_execution():
    """Verify multiple analytics tool calls merge summaries and structured results."""
    engine = PandasAnalyticsEngine()
    res = engine.execute_tool_calls(
        [
            ToolCallSpec(name="salary_stats", args={"skills": ["Python"]}),
            ToolCallSpec(name="count_jobs", args={"skills": ["Python"], "remote_allowed": True}),
        ]
    )
    assert res["type"] == "multi_tool_analytics"
    assert len(res["tool_results"]) == 2
    assert res["tool_results"][0]["tool"] == "salary_stats"
    assert res["tool_results"][1]["tool"] == "count_jobs"
    assert "Salary statistics" in res["summary"]
    assert "Python" in res["summary"]


def test_pandas_compound_analytics_filtering():
    """Verify compound QueryPlan filters match direct DataFrame counts."""
    engine = PandasAnalyticsEngine()
    plan = QueryPlan(
        intent="COUNTING_ANALYTICS",
        analytics_op="count",
        skills=["Python"],
        remote_allowed=True,
        location="Austin",
    )
    res = engine.execute_analytics_query(plan)
    df = engine.df
    expected = df[
        df["location"].str.contains("Austin", case=False, na=False, regex=False)
        & df["remote_allowed"].fillna(False).astype(bool)
        & (
            df["title"].str.contains(r"\bpython\b", case=False, na=False, regex=True)
            | df["description"].str.contains(r"\bpython\b", case=False, na=False, regex=True)
        )
    ]
    assert res["count"] == len(expected)
    assert res["filters"]["skills"] == ["Python"]
    assert res["filters"]["remote_allowed"] is True
    assert res["filters"]["location"] == "Austin"


def test_pandas_multiple_locations_match_any():
    """Multiple locations in PandasAnalyticsEngine must match ANY listed location (OR)."""
    engine = PandasAnalyticsEngine()
    c_austin = engine.run_tool("count_jobs", {"locations": ["Austin"]})["count"]
    c_ny = engine.run_tool("count_jobs", {"locations": ["New York"]})["count"]
    res_both = engine.run_tool("count_jobs", {"locations": ["Austin", "New York"]})

    assert res_both["filters"]["locations"] == ["Austin", "New York"]
    assert res_both["count"] >= max(c_austin, c_ny)
    assert res_both["count"] <= c_austin + c_ny
    assert "Austin | New York" in res_both["summary"]

    df = engine.df
    expected = df[
        df["location"].str.contains("Austin", case=False, na=False, regex=False)
        | df["location"].str.contains("New York", case=False, na=False, regex=False)
    ]
    assert res_both["count"] == len(expected)


def test_compare_skills_with_remote_filter_does_not_intersect_skills():
    """Regression: compare_skills filters by remote_allowed=True without intersecting skills."""
    engine = PandasAnalyticsEngine()
    res = engine.run_tool(
        "compare_skills",
        {"skills": ["Python", "TypeScript"], "remote_allowed": True},
    )
    assert res["type"] == "multi_skill_comparison"
    assert res["filters"]["remote_allowed"] is True
    assert "location" not in res["filters"]

    remote_df = engine.df[engine.df["remote_allowed"].fillna(False).astype(bool)]
    counts_by_skill = {entry["skill"]: entry["count"] for entry in res["skills"]}
    assert counts_by_skill["Python"] == engine.count_skill("Python", df_subset=remote_df)
    assert counts_by_skill["TypeScript"] == engine.count_skill("TypeScript", df_subset=remote_df)
    assert counts_by_skill["Python"] > counts_by_skill["TypeScript"] > 0


def test_pandas_salary_annualization_and_anomaly_exclusion(tmp_path):
    """Verify pay_period annualization (HOURLY, DAILY, WEEKLY, MONTHLY, YEARLY) and anomaly filtering."""
    records = [
        {"job_id": "1", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 50.0, "max_salary": 50.0, "pay_period": "HOURLY", "currency": "USD"},
        {"job_id": "2", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 400.0, "max_salary": 400.0, "pay_period": "DAILY", "currency": "USD"},
        {"job_id": "3", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 2000.0, "max_salary": 2000.0, "pay_period": "WEEKLY", "currency": "USD"},
        {"job_id": "4", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 10000.0, "max_salary": 10000.0, "pay_period": "MONTHLY", "currency": "USD"},
        {"job_id": "5", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 150000.0, "max_salary": 150000.0, "pay_period": "YEARLY", "currency": "USD"},
        {"job_id": "6", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 60.0, "max_salary": 60.0, "pay_period": None, "currency": "USD"},
        {"job_id": "7", "title": "Python Engineer", "location": "Toronto, ON", "description": "Python", "min_salary": 100.0, "max_salary": 100.0, "pay_period": "HOURLY", "currency": "CAD"},
        {"job_id": "8", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 125000.0, "max_salary": 150000.0, "pay_period": "HOURLY", "currency": "USD"},
        {"job_id": "9", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 80000.0, "max_salary": 100000.0, "pay_period": "MONTHLY", "currency": "USD"},
        {"job_id": "10", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 60.0, "max_salary": 67.0, "pay_period": "YEARLY", "currency": "USD"},
        {"job_id": "11", "title": "Python Engineer", "location": "Austin, TX", "description": "Python", "min_salary": 50.0, "max_salary": 5060.0, "pay_period": "HOURLY", "currency": "USD"},
    ]

    data_file = tmp_path / "jobs.jsonl"
    data_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    engine = PandasAnalyticsEngine(data_path=data_file)
    stats = engine.get_salary_stats()
    assert stats["total_matching_postings"] == 11
    assert stats["salary_reported_count"] == 6
    assert stats["min"] == 104000.0
    assert stats["max"] == 150000.0
    assert stats["median"] == 112000.0
    assert stats["mean"] == round((104000.0 * 3 + 120000.0 + 150000.0 + 124800.0) / 6.0, 2)
