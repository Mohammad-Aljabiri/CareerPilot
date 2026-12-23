"""Tests for CV Parser supporting PDF, text, and multimodal fallback interfaces."""

from __future__ import annotations

import io

import pypdf
import pytest

from careerpilot.cv_parser import CandidateProfile, CVParser


def create_minimal_pdf(text: str) -> bytes:
    """Create a minimal PDF file in memory containing the given text."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    # Use annotation or form text for a minimal self-contained test PDF
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def test_candidate_profile_schema():
    """Verify CandidateProfile model serialization and defaults."""
    profile = CandidateProfile(
        candidate_name="Alex Mercer",
        summary="Experienced Full Stack AI Engineer",
        technical_skills=["Python", "PyTorch", "FastAPI", "Docker"],
        tools_and_frameworks=["AWS", "Qdrant", "PostgreSQL"],
        years_of_experience=5.0,
        experience_level="Mid-Senior level",
        education=["B.S. Computer Science"],
        target_roles=["AI Engineer", "Backend Engineer"],
    )

    data = profile.model_dump()
    assert data["candidate_name"] == "Alex Mercer"
    assert "FastAPI" in data["technical_skills"]
    assert data["years_of_experience"] == 5.0
    assert profile.experience_level == "Mid-Senior level"


def test_cv_parser_text_extraction(tmp_path):
    """Verify text extraction from plain text and markdown files."""
    cv_content = (
        "# Jane Doe - Senior Software Engineer\n\n"
        "Skills: Python, Go, Kubernetes, Docker, PostgreSQL\n"
        "Experience: 6 years developing scalable distributed systems.\n"
    )
    cv_file = tmp_path / "resume.txt"
    cv_file.write_text(cv_content, encoding="utf-8")

    extracted = CVParser.extract_text_from_file(cv_file)
    assert "Jane Doe" in extracted
    assert "Kubernetes" in extracted
    assert not CVParser.is_scanned_or_sparse(extracted)


def test_cv_parser_sparse_detection():
    """Verify detection of sparse or scanned PDFs."""
    assert CVParser.is_scanned_or_sparse("", min_chars=100)
    assert CVParser.is_scanned_or_sparse("Scanned page 1", min_chars=100)
    assert not CVParser.is_scanned_or_sparse("A" * 200, min_chars=100)


def test_cv_parser_multimodal_interface():
    """Verify multimodal vision fallback handler interface."""
    dummy_bytes = b"%PDF-1.4 dummy content"
    result = CVParser.parse_with_multimodal(
        image_or_pdf_bytes=dummy_bytes,
        mime_type="application/pdf",
        prompt="Extract skills",
    )
    assert "[Multimodal Vision Mode Ready]" in result


def test_cv_parser_invalid_pdf_raises_runtime_error():
    """Verify corrupted or invalid PDF bytes raise a clean RuntimeError with actionable message."""
    with pytest.raises(RuntimeError, match="Error parsing PDF document"):
        CVParser.extract_text_from_pdf(b"not a valid pdf binary content")


def test_cv_parser_extract_text_from_valid_pdf():
    """Verify PDF extraction reads pages cleanly from memory."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = io.BytesIO()
    writer.write(stream)

    text = CVParser.extract_text_from_pdf(stream.getvalue())
    assert isinstance(text, str)


def test_cv_parser_extract_profile_with_llm_sends_full_text():
    """Verify extract_profile_with_llm sends full resume text (no truncation) and validates JSON."""
    import json
    from unittest.mock import MagicMock

    filler = "Experienced engineer coordinating cross-functional product deliveries. " * 40
    resume_text = (
        "--- Page 1 ---\n"
        f"Rami Haddad\n{filler}\n"
        "--- Page 2 ---\n"
        "Technical Skills: Rust, Kubernetes, Kafka\n"
        "Education:\n"
        "- B.S. in Computer Science, State University (GPA: 3.85/4.0)\n"
        "- Minor in Mathematics, College of Science\n"
    )
    assert len(resume_text) > 2500

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.generate_json.return_value = json.dumps(
        {
            "candidate_name": "Rami Haddad",
            "summary": "Backend engineer specializing in distributed systems.",
            "technical_skills": ["Rust"],
            "tools_and_frameworks": ["Kubernetes", "Kafka"],
            "years_of_experience": 5,
            "experience_level": "Mid-Senior level",
            "education": [
                "B.S. in Computer Science, State University (GPA: 3.85/4.0)",
                "Minor in Mathematics, College of Science",
            ],
            "target_roles": ["Backend Engineer"],
        }
    )

    profile = CVParser.extract_profile_with_llm(resume_text, synthesizer=mock_synth)
    assert profile is not None
    assert profile.candidate_name == "Rami Haddad"
    assert profile.technical_skills == ["Rust"]
    assert profile.tools_and_frameworks == ["Kafka", "Kubernetes"]
    assert profile.education == [
        "B.S. in Computer Science, State University (GPA: 3.85/4.0)",
        "Minor in Mathematics, College of Science",
    ]
    assert profile.raw_text == resume_text
    # Prompt must contain the tail of the resume and strip page markers
    sent_prompt = mock_synth.generate_json.call_args.args[0]
    assert "Rust, Kubernetes, Kafka" in sent_prompt
    assert "Minor in Mathematics, College of Science" in sent_prompt
    assert "--- Page 2 ---" not in sent_prompt


def test_cv_parser_extract_education_delegates_to_llm_and_handles_offline():
    """Verify extract_education uses LLM when online and returns [] when offline or invalid."""
    import json
    from unittest.mock import MagicMock

    mock_offline = MagicMock()
    mock_offline.is_configured = False
    assert CVParser.extract_education("B.S. Computer Science", synthesizer=mock_offline) == []

    mock_bad = MagicMock()
    mock_bad.is_configured = True
    mock_bad.generate_json.return_value = "{bad json"
    assert CVParser.extract_profile_with_llm("B.S. Computer Science", synthesizer=mock_bad) is None

    mock_ok = MagicMock()
    mock_ok.is_configured = True
    mock_ok.generate_json.return_value = json.dumps(
        {"education": ["M.Sc. in Machine Learning, Stanford University"]}
    )
    assert CVParser.extract_education("resume text", synthesizer=mock_ok) == [
        "M.Sc. in Machine Learning, Stanford University"
    ]
