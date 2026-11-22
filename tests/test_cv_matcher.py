"""Unit tests for CV Matcher and skills gap analysis engine."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from careerpilot.cv_matcher import CVMatcher, extract_skills
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.vector_store import CareerPilotVectorStore


@pytest.fixture(scope="module")
def embedder() -> BGEM3Embedder:
    return BGEM3Embedder(max_length=128)


@pytest.fixture
def test_vector_store(embedder: BGEM3Embedder) -> CareerPilotVectorStore:
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_cv_jobs", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    # Ingest 2 sample jobs with requirement chunks
    chunks = [
        {
            "chunk_id": "job101_0",
            "job_id": "job101",
            "title": "Machine Learning Engineer",
            "company_name": "DeepAI",
            "location": "San Francisco, CA",
            "work_type": "Full-time",
            "experience_level": "Mid-Senior level",
            "remote_allowed": True,
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Job Title: Machine Learning Engineer\nSection: Requirements\n\nMust have: Python, PyTorch, Docker, Kubernetes, AWS, and experience with LLMs.",
            "content": "Must have: Python, PyTorch, Docker, Kubernetes, AWS, and experience with LLMs.",
        },
        {
            "chunk_id": "job102_0",
            "job_id": "job102",
            "title": "Backend Web Developer",
            "company_name": "WebPros",
            "location": "New York, NY",
            "work_type": "Full-time",
            "experience_level": "Entry level",
            "remote_allowed": False,
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Job Title: Backend Web Developer\nSection: Requirements\n\nRequirements: Python, Django, PostgreSQL, Redis.",
            "content": "Requirements: Python, Django, PostgreSQL, Redis.",
        },
    ]

    texts = [c["text"] for c in chunks]
    dense_vecs, sparse_list = embedder.embed_texts(texts)
    store.upsert_chunks(chunks, dense_vecs, sparse_list)
    return store


def test_extract_skills_precision():
    """Verify regex taxonomy extraction handles punctuation, casing and avoids false positives."""
    sample_text = (
        "Senior Software Engineer experienced with Python, Docker, k8s (Kubernetes), "
        "and AWS. Built REST APIs in FastAPI and managed PostgreSQL databases. "
        "We need you to go ahead and implement features."
    )
    skills = extract_skills(sample_text)
    assert "Python" in skills
    assert "Docker" in skills
    assert "Kubernetes" in skills
    assert "AWS" in skills
    assert "FastAPI" in skills
    assert "PostgreSQL" in skills
    # Ensure "go ahead" does not trigger "Go" false positive
    assert "Go" not in skills


def test_cv_matcher_profile_extraction(embedder: BGEM3Embedder, test_vector_store: CareerPilotVectorStore):
    """Verify build_candidate_profile correctly populates CandidateProfile."""
    matcher = CVMatcher(vector_store=test_vector_store, embedder=embedder)

    cv_text = (
        "Alex Rivera - Machine Learning Engineer\n"
        "Summary: 4 years of experience building AI applications.\n"
        "Technical Skills: Python, PyTorch, Docker, FastAPI, Git, Linux.\n"
        "Education: B.S. in Computer Science.\n"
    )

    profile = matcher.build_candidate_profile(cv_text)
    assert "Python" in profile.technical_skills
    assert "PyTorch" in profile.technical_skills
    assert "Docker" in profile.tools_and_frameworks
    assert profile.years_of_experience == 4.0
    assert profile.experience_level == "Associate"


def test_cv_matcher_gap_analysis(embedder: BGEM3Embedder, test_vector_store: CareerPilotVectorStore):
    """Verify end-to-end CV matching, matched vs missing skills, and fit percentage."""
    matcher = CVMatcher(vector_store=test_vector_store, embedder=embedder)

    # Candidate has Python, PyTorch, Docker, but lacks Kubernetes and AWS
    candidate_cv = (
        "Candidate CV\n"
        "Role: Machine Learning Engineer\n"
        "Skills: Python, PyTorch, Docker.\n"
        "5 years of experience in AI and deep learning.\n"
    )

    report = matcher.match_cv(candidate_cv, top_k=5)
    assert report.total_jobs_evaluated > 0

    top_match = report.top_matches[0]
    assert top_match.job_id == "job101"
    assert "Python" in top_match.matched_skills
    assert "PyTorch" in top_match.matched_skills
    assert "Docker" in top_match.matched_skills
    assert "Kubernetes" in top_match.missing_skills
    assert "AWS" in top_match.missing_skills
    assert 0 < top_match.fit_percentage < 100
    assert len(top_match.recommendations) > 0
    assert any("Kubernetes" in rec or "AWS" in rec for rec in top_match.recommendations)
