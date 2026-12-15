"""Tests for Tri-Modal Router and Pandas Analytics Engine."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.router import QueryIntent, QueryPlan, TriModalRouter


def test_router_cv_matching():
    """Verify routing of CV submissions and file attachments."""
    router = TriModalRouter()

    # Query with CV text keywords
    dec1 = router.route("Here is my resume: 5 years experience in Python and PyTorch. What jobs suit me?")
    assert dec1.intent == QueryIntent.CV_MATCHING
    assert dec1.target_engine == "CVMatcher"

    # Query with file attachment
    dec2 = router.route("Find matching roles", has_file_attachment=True, file_name="resume.pdf")
    assert dec2.intent == QueryIntent.CV_MATCHING
    assert dec2.confidence == 1.0

    # Query matching skills
    dec3 = router.route("Match my skills against available AI positions.")
    assert dec3.intent == QueryIntent.CV_MATCHING


def test_router_counting_analytics():
    """Verify statistical queries route to pandas engine."""
    router = TriModalRouter()

    dec1 = router.route("How many jobs in the dataset require Docker?")
    assert dec1.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec1.target_engine == "PandasAnalyticsEngine"

    dec2 = router.route("What is the average salary for backend developers?")
    assert dec2.intent == QueryIntent.COUNTING_ANALYTICS

    dec3 = router.route("What percentage of postings are remote?")
    assert dec3.intent == QueryIntent.COUNTING_ANALYTICS


def test_router_semantic_retrieval():
    """Verify qualitative queries route to Hybrid RAG."""
    router = TriModalRouter()

    dec1 = router.route("What do AI engineering internships typically look like?")
    assert dec1.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec1.target_engine == "HybridRAGRetriever"

    dec2 = router.route("What are the key daily responsibilities of a staff engineer at StyleAI?")
    assert dec2.intent == QueryIntent.SEMANTIC_RETRIEVAL


def test_pandas_analytics_engine():
    """Verify PandasAnalyticsEngine execution over cleaned jobs dataset."""
    engine = PandasAnalyticsEngine()

    # Count skill (Docker)
    docker_count = engine.count_skill("Docker")
    assert isinstance(docker_count, int)
    assert docker_count > 0

    # Python count
    python_count = engine.count_skill("Python")
    assert python_count >= docker_count

    # Salary stats
    stats = engine.get_salary_stats("Engineer")
    assert "total_matching_postings" in stats
    assert stats["total_matching_postings"] > 0

    # Analytics query execution
    res = engine.execute_analytics_query("How many jobs mention Docker?")
    assert res["type"] == "skill_count"
    assert res["skill"] == "Docker"
    assert res["count"] == docker_count
    assert "summary" in res


def test_pandas_analytics_salary_with_location_and_plural():
    """Verify salary stats aggregation with role pluralization and location filter."""
    engine = PandasAnalyticsEngine()
    res = engine.execute_analytics_query("Average salary for AI engineers in Austin")
    assert res["type"] == "salary_stats"
    assert res["location_queried"] == "Austin"
    assert res["stats"]["salary_reported_count"] > 0
    assert res["stats"]["median"] > 100000.0
    assert "Austin" in res["summary"]
    assert "Median" in res["summary"]


def test_router_and_pandas_multi_skill_and_data_roles():
    """Verify multi-skill counts, comparison queries, and data-role top tools routing."""
    router = TriModalRouter()
    engine = PandasAnalyticsEngine()

    dec_tools = router.route("Most requested tools in data roles")
    assert dec_tools.intent == QueryIntent.COUNTING_ANALYTICS
    res_tools = engine.execute_analytics_query("Most requested tools in data roles")
    assert res_tools["type"] == "top_skills"
    assert res_tools["total_postings"] > 0
    top_names = [s["skill"] for s in res_tools["skills"]]
    assert "Python" in top_names
    assert "SQL" in top_names

    res_multi = engine.execute_analytics_query("How many job postings mention Docker, Kubernetes, or AWS?")
    assert res_multi["type"] == "multi_skill_count"
    multi_names = {s["skill"] for s in res_multi["skills"]}
    assert multi_names == {"Docker", "Kubernetes", "AWS"}
    assert res_multi["any_match_count"] >= max(s["count"] for s in res_multi["skills"])

    dec_cmp = router.route("How many postings mention Python vs TypeScript?")
    assert dec_cmp.intent == QueryIntent.COUNTING_ANALYTICS
    res_cmp = engine.execute_analytics_query("How many postings mention Python vs TypeScript?")
    assert res_cmp["type"] == "multi_skill_comparison"
    cmp_names = {s["skill"] for s in res_cmp["skills"]}
    assert cmp_names == {"Python", "TypeScript"}
    assert "Comparison" in res_cmp["summary"]


def test_router_docx_not_accepted_as_attachment():
    """Verify .docx filename alone does not trigger Rule 1 CV attachment routing."""
    router = TriModalRouter()
    dec = router.route("Tell me about AI roles", has_file_attachment=False, file_name="resume.docx")
    assert dec.intent == QueryIntent.SEMANTIC_RETRIEVAL


def test_router_qualitative_comparisons_route_to_semantic_retrieval():
    """Verify qualitative role/responsibility comparisons route to SEMANTIC_RETRIEVAL, not Pandas."""
    router = TriModalRouter(offline=True)

    q1 = "Compare responsibilities of ML engineer vs data scientist"
    dec1 = router.route(q1)
    assert dec1.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec1.target_engine == "HybridRAGRetriever"
    assert dec1.plan is not None
    assert dec1.plan.intent == "SEMANTIC_RETRIEVAL"
    assert dec1.plan.analytics_op is None

    q2 = "What is the difference between ML engineer and data scientist roles?"
    dec2 = router.route(q2)
    assert dec2.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec2.target_engine == "HybridRAGRetriever"

    # Quantitative comparisons still route to COUNTING_ANALYTICS
    dec_sal = router.route("Compare salaries of ML engineer vs data scientist")
    assert dec_sal.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_sal.plan is not None
    assert dec_sal.plan.analytics_op == "salary_stats"

    dec_skill = router.route("Compare Python vs TypeScript")
    assert dec_skill.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_skill.plan is not None
    assert dec_skill.plan.analytics_op == "compare_skills"


def test_pandas_compound_analytics_filtering():
    """Verify compound queries filter by skills, remote_allowed, location, roles, and experience."""
    engine = PandasAnalyticsEngine()
    router = TriModalRouter(offline=True)

    query = "How many remote Python jobs in Austin?"
    dec = router.route(query)
    assert dec.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec.plan is not None
    assert dec.plan.skills == ["Python"]
    assert dec.plan.remote_allowed is True
    assert dec.plan.location == "Austin"

    res = engine.execute_analytics_query(dec.plan)
    # Cross-check against direct DataFrame filtering
    df = engine.df
    expected = df[
        df["location"].str.contains("Austin", case=False, na=False)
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
    assert "Python" in res["summary"]
    assert "Austin" in res["summary"]
    assert "remote_allowed=True" in res["summary"]

    # Also verify raw-string backwards compatibility produces the same filtered count
    res_raw = engine.execute_analytics_query(query)
    assert res_raw["count"] == len(expected)

    # Verify composable QueryPlan with role + experience_level + skill + remote_allowed
    comp_plan = QueryPlan(
        intent="COUNTING_ANALYTICS",
        analytics_op="count",
        roles=["data scientist"],
        skills=["Python"],
        remote_allowed=True,
        experience_level="Mid-Senior level",
    )
    res_comp = engine.execute_analytics_query(comp_plan)
    assert res_comp["filters"]["experience_level"] == "Mid-Senior level"
    assert res_comp["filters"]["roles"] == ["data scientist"]
    assert res_comp["count"] <= len(df)


def test_pandas_salary_annualization_and_anomaly_exclusion(tmp_path):
    """Verify pay_period annualization (HOURLY, DAILY, WEEKLY, MONTHLY, YEARLY) and anomaly filtering."""
    records = [
        # Valid rows across every pay_period
        {
            "job_id": "1",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 50.0,
            "max_salary": 50.0,
            "pay_period": "HOURLY",
            "currency": "USD",
        },
        {
            "job_id": "2",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 400.0,
            "max_salary": 400.0,
            "pay_period": "DAILY",
            "currency": "USD",
        },
        {
            "job_id": "3",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 2000.0,
            "max_salary": 2000.0,
            "pay_period": "WEEKLY",
            "currency": "USD",
        },
        {
            "job_id": "4",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 10000.0,
            "max_salary": 10000.0,
            "pay_period": "MONTHLY",
            "currency": "USD",
        },
        {
            "job_id": "5",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 150000.0,
            "max_salary": 150000.0,
            "pay_period": "YEARLY",
            "currency": "USD",
        },
        # Missing pay_period -> numeric heuristic fallback (< 500 treated as hourly)
        {
            "job_id": "6",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 60.0,
            "max_salary": 60.0,
            "pay_period": None,
            "currency": "USD",
        },
        # Non-USD currency -> excluded
        {
            "job_id": "7",
            "title": "Python Engineer",
            "location": "Toronto, ON",
            "description": "Python",
            "min_salary": 100.0,
            "max_salary": 100.0,
            "pay_period": "HOURLY",
            "currency": "CAD",
        },
        # Anomalous HOURLY (annual figure mislabeled as HOURLY) -> excluded
        {
            "job_id": "8",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 125000.0,
            "max_salary": 150000.0,
            "pay_period": "HOURLY",
            "currency": "USD",
        },
        # Anomalous MONTHLY -> excluded
        {
            "job_id": "9",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 80000.0,
            "max_salary": 100000.0,
            "pay_period": "MONTHLY",
            "currency": "USD",
        },
        # Anomalous YEARLY (hourly rate mislabeled as YEARLY) -> excluded
        {
            "job_id": "10",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 60.0,
            "max_salary": 67.0,
            "pay_period": "YEARLY",
            "currency": "USD",
        },
        # Anomalous huge spread typo -> excluded
        {
            "job_id": "11",
            "title": "Python Engineer",
            "location": "Austin, TX",
            "description": "Python",
            "min_salary": 50.0,
            "max_salary": 5060.0,
            "pay_period": "HOURLY",
            "currency": "USD",
        },
    ]

    data_file = tmp_path / "jobs.jsonl"
    data_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    engine = PandasAnalyticsEngine(data_path=data_file)
    stats = engine.get_salary_stats()
    # Expected valid annualized values:
    # 50*2080=104000, 400*260=104000, 2000*52=104000, 10000*12=120000, 150000, 60*2080=124800
    assert stats["total_matching_postings"] == 11
    assert stats["salary_reported_count"] == 6
    assert stats["min"] == 104000.0
    assert stats["max"] == 150000.0
    assert stats["median"] == 112000.0
    assert stats["mean"] == round((104000.0 * 3 + 120000.0 + 150000.0 + 124800.0) / 6.0, 2)


def test_router_llm_planning_and_graceful_fallback(monkeypatch):
    """Verify LLM-assisted QueryPlan validation and automatic fallback to regex on errors."""
    # 1. Valid Gemini JSON output is parsed into QueryPlan
    valid_plan_json = json.dumps(
        {
            "intent": "COUNTING_ANALYTICS",
            "analytics_op": "count",
            "roles": ["ML engineer"],
            "skills": ["Python"],
            "location": "Austin",
            "remote_allowed": True,
            "experience_level": "Mid-Senior level",
        }
    )
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": valid_plan_json}]}}]
    }
    mock_client.post.return_value = mock_resp

    synth = GeminiSynthesizer(api_key="fake-test-key", http_client=mock_client)
    router = TriModalRouter(synthesizer=synth)
    dec = router.route("How many remote senior ML engineer Python jobs in Austin?")
    assert dec.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec.plan is not None
    assert dec.plan.roles == ["ML engineer"]
    assert dec.plan.skills == ["Python"]
    assert dec.plan.location == "Austin"
    assert dec.plan.remote_allowed is True
    assert dec.plan.experience_level == "Mid-Senior level"

    # 2. Invalid JSON from Gemini -> falls back to deterministic regex router
    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "{not valid json"}]}}]
    }
    mock_client.post.return_value = bad_resp
    dec_bad_json = router.route("Compare responsibilities of ML engineer vs data scientist")
    assert dec_bad_json.intent == QueryIntent.SEMANTIC_RETRIEVAL
    assert dec_bad_json.plan is not None

    # 3. Invalid schema enum from Gemini -> falls back to deterministic regex router
    bad_schema_resp = MagicMock()
    bad_schema_resp.status_code = 200
    bad_schema_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"intent": "UNKNOWN_INTENT"}'}]}}]
    }
    mock_client.post.return_value = bad_schema_resp
    dec_bad_schema = router.route("How many remote Python jobs in Austin?")
    assert dec_bad_schema.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_bad_schema.plan is not None
    assert dec_bad_schema.plan.skills == ["Python"]
    assert dec_bad_schema.plan.remote_allowed is True
    assert dec_bad_schema.plan.location == "Austin"

    # 4. Gemini unavailable (API key unset / HTTP failure / offline mode) -> regex fallback
    monkeypatch.setenv("CAREERPILOT_OFFLINE", "1")
    mock_client.post.reset_mock()
    dec_offline = router.route("How many jobs mention Docker?")
    assert dec_offline.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_offline.plan is not None
    assert dec_offline.plan.skills == ["Docker"]
    mock_client.post.assert_not_called()

    monkeypatch.delenv("CAREERPILOT_OFFLINE", raising=False)
    no_key_synth = GeminiSynthesizer(api_key="")
    no_key_router = TriModalRouter(synthesizer=no_key_synth)
    dec_nokey = no_key_router.route("How many jobs mention Docker?")
    assert dec_nokey.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec_nokey.plan is not None
    assert dec_nokey.plan.skills == ["Docker"]


def test_compare_skills_with_remote_filter_does_not_intersect_skills():
    """Regression: compare_skills filters by remote_allowed=True without intersecting skills."""
    router = TriModalRouter(offline=True)
    engine = PandasAnalyticsEngine()

    query = "Compare Python vs TypeScript in remote jobs"
    dec = router.route(query)
    assert dec.intent == QueryIntent.COUNTING_ANALYTICS
    assert dec.plan is not None
    assert dec.plan.analytics_op == "compare_skills"
    assert dec.plan.remote_allowed is True
    assert dec.plan.location is None
    assert set(dec.plan.skills) == {"Python", "TypeScript"}

    res = engine.execute_analytics_query(dec.plan)
    assert res["type"] == "multi_skill_comparison"
    assert res["filters"]["remote_allowed"] is True
    assert "location" not in res["filters"]

    # Independent counts over remote postings must exceed the intersection of both skills
    remote_df = engine.df[engine.df["remote_allowed"].fillna(False).astype(bool)]
    expected_python = engine.count_skill("Python", df_subset=remote_df)
    expected_ts = engine.count_skill("TypeScript", df_subset=remote_df)
    counts_by_skill = {entry["skill"]: entry["count"] for entry in res["skills"]}
    assert counts_by_skill["Python"] == expected_python
    assert counts_by_skill["TypeScript"] == expected_ts
    assert counts_by_skill["Python"] > counts_by_skill["TypeScript"] > 0
