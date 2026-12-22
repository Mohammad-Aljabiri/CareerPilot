"""Tests for section-aware job chunking and metadata enrichment."""

from careerpilot.chunker import (
    chunk_job,
    extract_sections,
    normalize_job_text,
    split_long_text,
)


def test_normalize_job_text_fixes_glued_headings():
    raw = "Expectations.ResponsibilitiesBuild intuitive web applications.Qualifications5+ years experience."
    normalized = normalize_job_text(raw)
    assert "Responsibilities:" in normalized
    assert "Qualifications:" in normalized


def test_extract_sections_standard_headers():
    desc = """
    About StyleAI:
    We are building the future of marketing automation.

    Responsibilities:
    - Build machine learning pipelines and FastAPI backends.
    - Deploy services to Kubernetes and AWS.

    Qualifications:
    - 3+ years experience with Python, PyTorch, and Docker.
    - BS or MS in Computer Science.

    Benefits:
    - Competitive salary and equity.
    - 100% remote flexibility and health insurance.
    """
    sections = extract_sections(desc)
    sec_types = [s["section_type"] for s in sections]
    assert "about" in sec_types
    assert "responsibilities" in sec_types
    assert "requirements" in sec_types
    assert "benefits" in sec_types


def test_extract_sections_fallback_when_no_headers():
    desc = "We are looking for a skilled fullstack developer with React and Python skills to build software."
    sections = extract_sections(desc)
    assert len(sections) == 1
    assert sections[0]["section_type"] == "general"
    assert sections[0]["content"] == desc


def test_split_long_text_respects_max_chars():
    long_text = ("Python PyTorch FastAPI Docker Kubernetes " * 100).strip()
    max_chars = 500
    chunks = split_long_text(long_text, max_chars=max_chars, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c) <= max_chars


def test_chunk_job_attaches_all_required_metadata():
    sample_job = {
        "job_id": "987654",
        "title": "AI Engineering Intern",
        "company_name": "TechCorp AI",
        "location": "San Francisco, CA",
        "formatted_work_type": "Internship",
        "formatted_experience_level": "Internship",
        "remote_allowed": True,
        "min_salary": 45.0,
        "max_salary": 60.0,
        "currency": "USD",
        "pay_period": "HOURLY",
        "job_posting_url": "https://www.linkedin.com/jobs/view/987654",
        "application_url": "https://techcorp.ai/careers/intern",
        "description": """
        About Us:
        TechCorp builds cutting edge generative AI agents.

        Responsibilities:
        Develop LLM evaluations and fine-tuning pipelines.

        Requirements:
        Pursuing degree in CS, proficiency in Python, PyTorch, and RAG architectures.

        Perks:
        Mentorship from senior researchers, paid housing stipend.
        """,
    }

    chunks = chunk_job(sample_job, max_chars=1200)
    assert len(chunks) >= 3

    for idx, chunk in enumerate(chunks):
        assert chunk["job_id"] == "987654"
        assert chunk["chunk_id"] == f"987654_{idx}"
        assert chunk["title"] == "AI Engineering Intern"
        assert chunk["company_name"] == "TechCorp AI"
        assert chunk["location"] == "San Francisco, CA"
        assert chunk["work_type"] == "Internship"
        assert chunk["experience_level"] == "Internship"
        assert chunk["remote_allowed"] is True
        assert chunk["min_salary"] == 45.0
        assert chunk["max_salary"] == 60.0
        assert chunk["job_posting_url"] == "https://www.linkedin.com/jobs/view/987654"
        assert chunk["application_url"] == "https://techcorp.ai/careers/intern"
        assert chunk["chunk_index"] == idx
        assert chunk["total_chunks_in_job"] == len(chunks)
        # Searchable context header is present
        assert "Job Title: AI Engineering Intern" in chunk["text"]
        assert "Company: TechCorp AI" in chunk["text"]
        assert "Workplace: Remote" in chunk["text"]
        assert "Section: " in chunk["text"]
        assert len(chunk["content"]) > 0


def test_chunk_job_skills_desc_fallback():
    sample_job = {
        "job_id": "112233",
        "title": "Software Engineer",
        "company_name": "DevStudio",
        "description": "Come join our team and build awesome web applications with us.",
        "skills_desc": "Proficiency in JavaScript, TypeScript, React, and Node.js.",
    }
    chunks = chunk_job(sample_job)
    req_chunks = [c for c in chunks if c["section_type"] == "requirements"]
    assert len(req_chunks) >= 1
    assert "TypeScript" in req_chunks[0]["content"]


def test_split_long_text_overlap_does_not_exceed_max_chars():
    unit1 = "A" * 1400
    unit2 = "B" * 150
    unit3 = "C" * 1500
    text = f"{unit1}\n{unit2}\n{unit3}"
    max_chars = 1600
    chunks = split_long_text(text, max_chars=max_chars, overlap=150)
    assert len(chunks) == 2
    for c in chunks:
        assert len(c) <= max_chars


def test_split_long_text_preserves_order_before_oversized_sentence():
    short_intro = "FIRST_SENTENCE."
    long_sentence = ("word " * 400).strip() + "."
    short_outro = "LAST_SENTENCE."
    text = f"{short_intro} {long_sentence} {short_outro}"
    chunks = split_long_text(text, max_chars=500, overlap=0)
    joined = " ".join(chunks)
    assert joined.index("FIRST_SENTENCE.") < joined.index("word")
    assert joined.index("word") < joined.index("LAST_SENTENCE.")
