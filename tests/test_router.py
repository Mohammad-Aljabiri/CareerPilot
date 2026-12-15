"""Tests for Tri-Modal Router and Pandas Analytics Engine."""

from __future__ import annotations

import pytest

from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.router import QueryIntent, TriModalRouter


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
