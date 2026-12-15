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


def test_cv_parser_extract_education_patterns():
    """Verify education extraction detects degrees, institutions, and GPA lines cleanly."""
    resume_text = (
        "Alex Rivera\n"
        "Summary: Experienced Scrum Master with 500 ms latency optimization experience.\n"
        "Education:\n"
        "- B.S. in Computer Science, University of California, Berkeley\n"
        "- M.Sc. in Machine Learning, Stanford University, GPA: 3.92/4.0\n"
        "- Ph.D. in Artificial Intelligence\n"
        "Bachelor of Arts in Economics, Boston College\n"
        "Master of Business Administration (MBA)\n"
    )
    education = CVParser.extract_education(resume_text)
    assert len(education) == 5
    assert "B.S. in Computer Science, University of California, Berkeley" in education
    assert "M.Sc. in Machine Learning, Stanford University, GPA: 3.92/4.0" in education
    assert "Ph.D. in Artificial Intelligence" in education
    assert "Bachelor of Arts in Economics, Boston College" in education
    assert "Master of Business Administration (MBA)" in education
    assert not any("Scrum Master" in item or "500 ms" in item for item in education)


def test_cv_parser_extract_education_empty():
    """Verify education extraction returns empty list when no education patterns exist."""
    resume_text = (
        "Jane Doe - Senior DevOps Engineer\n"
        "Skills: Docker, Kubernetes, AWS, Terraform\n"
        "5 years of experience running production clusters.\n"
    )
    assert CVParser.extract_education(resume_text) == []


def test_cv_parser_extract_education_stops_at_next_section():
    """Regression test: Education extraction must stop at Experience/Projects headings."""
    synthetic_cv = (
        "Rami Haddad\n"
        "Junior AI Engineer\n\n"
        "Education\n"
        "- B.S. in Computer Science, State University (GPA: 3.85/4.0)\n"
        "- Minor in Mathematics, College of Science\n\n"
        "Experience\n"
        "AI Engineer Intern, SynthCorp\n"
        "- Built a RAG Q&A assistant over university handbook and college lab policies.\n"
        "- Negotiated partnerships with university clubs and BA program coordinators.\n"
        "- Collaborated with Master data architects on Python pipelines.\n\n"
        "Projects\n"
        "- Open-source LLM evaluator for M.S. student capstone benchmarks.\n"
    )
    education = CVParser.extract_education(synthetic_cv)
    assert education == [
        "B.S. in Computer Science, State University (GPA: 3.85/4.0)",
        "Minor in Mathematics, College of Science",
    ]
