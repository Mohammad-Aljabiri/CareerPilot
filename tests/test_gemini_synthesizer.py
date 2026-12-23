"""Tests for Gemini LLM synthesizer module."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.retriever import SourceCitation


@pytest.fixture
def sample_citations() -> list[SourceCitation]:
    """Sample citation fixture for synthesizer tests."""
    return [
        SourceCitation(
            chunk_id="c1",
            job_id="j1",
            title="Machine Learning Intern",
            company_name="DeepMind",
            location="London, UK",
            job_posting_url="https://www.linkedin.com/jobs/view/j1",
            section_type="requirements",
            section_title="Requirements",
            content="Candidates should have strong knowledge of Python, PyTorch, Linear Algebra, and Docker.",
        ),
        SourceCitation(
            chunk_id="c2",
            job_id="j2",
            title="AI Engineering Intern",
            company_name="StyleAI",
            location="San Francisco, CA",
            job_posting_url="https://www.linkedin.com/jobs/view/j2",
            section_type="requirements",
            section_title="Qualifications",
            content="Looking for students familiar with LLMs, LangChain, Python, and Git.",
        ),
    ]


def test_gemini_synthesizer_offline_extraction_when_no_key(sample_citations):
    """Verify fallback to offline extraction with notice when no API key is provided."""
    synth = GeminiSynthesizer(api_key="")
    assert synth.is_configured is False

    summary = synth.synthesize_response(
        query="What do ML internships look for?",
        grounded_context="[1] Machine Learning Intern at DeepMind\n[2] AI Engineering Intern at StyleAI",
        citations=sample_citations,
    )

    assert "Gemini API Key Not Configured" in summary
    assert "Python" in summary
    assert "PyTorch" in summary
    assert "DeepMind" in summary


def test_gemini_synthesizer_online_call_success(sample_citations):
    """Verify Gemini API HTTP call parses successful response when key is present."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": "Based on the retrieved postings, ML internships require Python, PyTorch [1], and experience with LLMs [2]."
                        }
                    ]
                }
            }
        ]
    }
    mock_client.post.return_value = mock_response

    synth = GeminiSynthesizer(api_key="fake-test-key", http_client=mock_client)
    assert synth.is_configured is True

    summary = synth.synthesize_response(
        query="What do ML internships look for?",
        grounded_context="...",
        citations=sample_citations,
    )

    mock_client.post.assert_called_once()
    assert "ML internships require Python, PyTorch [1]" in summary
    sent_payload = mock_client.post.call_args.kwargs["json"]
    prompt_text = sent_payload["contents"][0]["parts"][0]["text"]
    assert "[1][2]" in prompt_text


def test_gemini_synthesizer_error_fallback(sample_citations):
    """Verify synthesizer falls back to extraction when Gemini API returns HTTP error."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 403
    mock_response.text = '{"error": {"message": "API key not valid"}}'
    mock_client.post.return_value = mock_response

    synth = GeminiSynthesizer(api_key="invalid-key", http_client=mock_client)

    summary = synth.synthesize_response(
        query="What do ML internships look for?",
        grounded_context="...",
        citations=sample_citations,
    )

    assert "Gemini API Error" in summary
    assert "Python" in summary


def test_gemini_synthesizer_closes_managed_client(sample_citations):
    """Verify synthesizer creates and closes an httpx.Client when none is injected."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "**Takeaway:** Python required [1]."}]}}]
    }
    mock_client.post.return_value = mock_response

    synth = GeminiSynthesizer(api_key="fake-test-key", http_client=None)
    with patch("careerpilot.gemini_synthesizer.httpx.Client", return_value=mock_client):
        summary = synth.synthesize_response("Python?", "...", sample_citations)

    mock_client.__enter__.assert_called_once()
    mock_client.__exit__.assert_called_once()
    assert "Python required" in summary


def test_gemini_synthesizer_generate_json_uses_short_timeout():
    """Verify generate_json creates httpx.Client with timeout <= 10s."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"intent": "SEMANTIC_RETRIEVAL"}'}]}}]
    }
    mock_client.post.return_value = mock_response

    synth = GeminiSynthesizer(api_key="fake-test-key", http_client=None)
    with patch("careerpilot.gemini_synthesizer.httpx.Client", return_value=mock_client) as client_cls:
        out = synth.generate_json("Return JSON")

    assert out == '{"intent": "SEMANTIC_RETRIEVAL"}'
    client_cls.assert_called_once()
    assert client_cls.call_args.kwargs["timeout"] <= 10.0


def test_gemini_synthesizer_call_with_tools():
    """Verify call_with_tools sends functionDeclarations and parses functionCall responses."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "count_jobs", "args": {"skills": ["Docker"]}}},
                        {"functionCall": {"name": "salary_stats", "args": {"skills": ["Docker"]}}},
                    ]
                }
            }
        ]
    }
    mock_client.post.return_value = mock_response

    synth = GeminiSynthesizer(api_key="fake-test-key", http_client=mock_client)
    result = synth.call_with_tools(
        prompt="Count and salary for Docker",
        tool_declarations=[{"name": "count_jobs", "description": "Count", "parameters": {"type": "OBJECT"}}],
    )
    assert result is not None
    assert result["function_calls"] == [
        {"name": "count_jobs", "args": {"skills": ["Docker"]}},
        {"name": "salary_stats", "args": {"skills": ["Docker"]}},
    ]
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert "tools" in sent_payload
    assert sent_payload["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"


def test_gemini_synthesizer_call_with_tools_returns_none_offline_or_error():
    """Verify call_with_tools returns None when unconfigured or on HTTP error."""
    assert GeminiSynthesizer(api_key="").call_with_tools("q", []) is None

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.text = "error"
    mock_client.post.return_value = mock_resp
    assert GeminiSynthesizer(api_key="fake-key", http_client=mock_client).call_with_tools("q", []) is None


def test_gemini_synthesizer_generate_json_detects_max_tokens(caplog):
    """Verify generate_json logs a warning and returns None when finishReason=MAX_TOKENS."""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"text": '{"candidate_name": "Cut off'}]},
            }
        ],
        "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 1024},
    }
    mock_client.post.return_value = mock_resp

    synth = GeminiSynthesizer(api_key="fake-key", http_client=mock_client)
    with caplog.at_level("WARNING"):
        assert synth.generate_json("Return profile JSON", max_output_tokens=1024) is None
    assert "MAX_TOKENS" in caplog.text
