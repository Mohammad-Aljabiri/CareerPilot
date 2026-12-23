"""Tool-selection test set validating router schemas, dispatch, and optional live Gemini accuracy."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.router import (
    ANALYTICS_TOOL_NAMES,
    TOOL_ARG_MODELS,
    TOOL_DECLARATIONS,
    QueryIntent,
    TriModalRouter,
    validate_tool_calls,
)

CASES_FILE = Path(__file__).resolve().parent / "data" / "tool_selection_cases.jsonl"


def _load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in CASES_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


TOOL_SELECTION_CASES = _load_cases()


def test_tool_declarations_match_pydantic_models():
    """Every declared Gemini tool must have a matching Pydantic arg model."""
    declared_names = {d["name"] for d in TOOL_DECLARATIONS}
    assert declared_names == set(TOOL_ARG_MODELS.keys())
    assert ANALYTICS_TOOL_NAMES.issubset(declared_names)
    assert len(TOOL_SELECTION_CASES) >= 25


@pytest.mark.parametrize("case", TOOL_SELECTION_CASES, ids=[c["id"] for c in TOOL_SELECTION_CASES])
def test_tool_selection_contract_and_dispatch(case: dict[str, Any]):
    """Validate every labeled tool-selection case routes and validates cleanly."""
    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.call_with_tools.return_value = {
        "function_calls": case["expected_tools"],
        "raw_text": None,
    }

    router = TriModalRouter(synthesizer=mock_synth, offline=False)
    decision = router.route(case["query"])

    assert decision.mode == "online"
    assert decision.intent.value == case["expected_intent"]
    assert [tc.name for tc in decision.tool_calls] == [t["name"] for t in case["expected_tools"]]


def test_analytics_tool_selection_cases_execute_in_pandas():
    """Execute every analytics call in the labeled set against the real dataset."""
    engine = PandasAnalyticsEngine()
    analytics_cases = [c for c in TOOL_SELECTION_CASES if c["expected_intent"] == "counting_analytics"]
    assert analytics_cases

    for case in analytics_cases:
        analytics_tools = [t for t in case["expected_tools"] if t["name"] in ANALYTICS_TOOL_NAMES]
        assert analytics_tools
        res = engine.execute_tool_calls(analytics_tools)
        assert isinstance(res.get("summary"), str) and res["summary"].strip()
        if len(analytics_tools) > 1:
            assert res["type"] == "multi_tool_analytics"
            assert len(res["tool_results"]) == len(analytics_tools)


@pytest.mark.parametrize(
    "bad_calls",
    [
        [],
        [{"name": "drop_database", "args": {}}],
        [{"name": "compare_skills", "args": {"skills": ["Python"]}}],
        [{"name": "count_jobs", "args": {"experience_level": "ninja-level"}}],
        [{"name": "top_skills", "args": {"limit": 999}}],
        [{"name": "search_jobs", "args": {"unexpected_field": "abc"}}],
        [{"name": "count_jobs", "args": "not-a-dict"}],
        [{"name": "match_cv", "args": {}}],
        [{"name": "match_cv", "args": {"has_resume_text": []}}],
    ],
)
def test_validate_tool_calls_rejects_invalid_payloads(bad_calls: list[Any]):
    """Invalid tool names, schemas, enums, or extra fields must be rejected."""
    assert validate_tool_calls(bad_calls) is None


@pytest.mark.skipif(
    os.getenv("LIVE_TOOL_EVAL") != "1",
    reason="Set LIVE_TOOL_EVAL=1 with GEMINI_API_KEY to score live Gemini tool selection.",
)
def test_live_gemini_tool_selection_accuracy():
    """Optional live benchmark scoring Gemini tool selection against the labeled dataset."""
    from dotenv import dotenv_values

    env_file = Path(__file__).resolve().parent.parent / ".env"
    file_env = dotenv_values(env_file) if env_file.exists() else {}
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or file_env.get("GEMINI_API_KEY")
        or file_env.get("GOOGLE_API_KEY")
        or ""
    ).strip()
    model_name = (os.getenv("GEMINI_MODEL") or file_env.get("GEMINI_MODEL") or "gemini-3.8-flash").strip()
    synth = GeminiSynthesizer(api_key=api_key, model_name=model_name)
    assert synth.is_configured, "GEMINI_API_KEY must be set for LIVE_TOOL_EVAL=1"
    router = TriModalRouter(synthesizer=synth, offline=False)

    exact_tool_hits = 0
    intent_hits = 0
    failures: list[str] = []

    for case in TOOL_SELECTION_CASES:
        decision = router.route(case["query"])
        got_tools = sorted(tc.name for tc in decision.tool_calls)
        exp_tools = sorted(t["name"] for t in case["expected_tools"])
        if decision.intent == QueryIntent(case["expected_intent"]):
            intent_hits += 1
        if got_tools == exp_tools:
            exact_tool_hits += 1
        else:
            failures.append(f"{case['id']}: expected={exp_tools}, got={got_tools}")

    n = len(TOOL_SELECTION_CASES)
    assert intent_hits / n >= 0.85, f"Intent accuracy too low ({intent_hits}/{n}): {failures}"
    assert exact_tool_hits / n >= 0.80, f"Tool accuracy too low ({exact_tool_hits}/{n}): {failures}"
