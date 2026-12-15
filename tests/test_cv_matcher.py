"""Unit tests for CV Matcher and skills gap analysis engine."""

from __future__ import annotations

from unittest.mock import MagicMock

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


@pytest.mark.parametrize(
    "text",
    [
        "Leading go-to-market strategy for enterprise SaaS",
        "Go-to-market execution and sales enablement",
        "Always ready to go and collaborate across teams",
        "Mobile-first, on-the-go analytics workflows",
    ],
)
def test_extract_skills_go_rejects_english_phrases(text: str):
    """Verify 'Go' does not false-positive on everyday lowercase or hyphenated English phrases."""
    assert "Go" not in extract_skills(text)


@pytest.mark.parametrize(
    "text",
    [
        "Built backend microservices in Go (Golang) and Docker",
        "3+ years experience with Python, Go, and Kubernetes",
    ],
)
def test_extract_skills_go_matches_programming_language(text: str):
    """Verify 'Go' matches genuine Go/Golang programming language mentions."""
    assert "Go" in extract_skills(text)


def test_build_candidate_profile_preserves_role_acronyms():
    """Verify detected target roles preserve standard uppercase/mixed-case acronyms."""
    matcher = CVMatcher(vector_store=MagicMock(), embedder=MagicMock())
    cv_text = (
        "Samira Patel\n"
        "Target Roles: AI Engineer, ML Engineer, NLP Engineer, DevOps Engineer, "
        "QA Engineer, SRE, UI/UX Designer, Full-Stack Engineer.\n"
        "Skills: Python, Docker.\n"
    )
    profile = matcher.build_candidate_profile(cv_text)
    for expected in [
        "AI Engineer",
        "ML Engineer",
        "NLP Engineer",
        "DevOps Engineer",
        "QA Engineer",
        "SRE",
        "UI/UX Designer",
        "Full-Stack Engineer",
    ]:
        assert expected in profile.target_roles


@pytest.mark.slow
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
    assert profile.education == ["B.S. in Computer Science."]


@pytest.mark.slow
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


@pytest.mark.slow
def test_zero_skill_job_not_100_fit_and_cannot_outrank_matched_job(embedder: BGEM3Embedder):
    """Verify jobs with zero extracted taxonomy skills get 0.0% fit and never outrank skill-matched jobs."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_zero_skill", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    chunks = [
        {
            "chunk_id": "job_zero_0",
            "job_id": "job_zero",
            "title": "Executive Office Coordinator",
            "company_name": "AdminCo",
            "location": "Remote",
            "work_type": "Full-time",
            "experience_level": "Associate",
            "remote_allowed": True,
            "section_type": "general",
            "section_title": "Overview",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Executive Office Coordinator managing calendars, travel booking, and vendor invoices.",
            "content": "Managing calendars, travel booking, and vendor invoices.",
        },
        {
            "chunk_id": "job_tech_0",
            "job_id": "job_tech",
            "title": "Backend Engineer",
            "company_name": "ApiCorp",
            "location": "Remote",
            "work_type": "Full-time",
            "experience_level": "Associate",
            "remote_allowed": True,
            "section_type": "general",
            "section_title": "Overview",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Backend Engineer building APIs with Python, FastAPI, Docker, and PostgreSQL.",
            "content": "Building APIs with Python, FastAPI, Docker, and PostgreSQL.",
        },
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["text"] for c in chunks])
    store.upsert_chunks(chunks, dense_vecs, sparse_list)

    matcher = CVMatcher(vector_store=store, embedder=embedder)
    cv_text = (
        "Candidate Profile\n"
        "Skills: Python, FastAPI, Docker.\n"
        "3 years of experience building web services.\n"
    )
    report = matcher.match_cv(cv_text, top_k=5)
    assert len(report.top_matches) == 2

    by_id = {m.job_id: m for m in report.top_matches}
    assert by_id["job_zero"].required_skills == []
    assert by_id["job_zero"].fit_percentage == 0.0
    assert report.top_matches[0].job_id == "job_tech"
    assert report.top_matches[0].fit_percentage > 0.0


@pytest.mark.slow
def test_non_ai_resume_does_not_inject_software_engineer_ai(
    embedder: BGEM3Embedder,
    test_vector_store: CareerPilotVectorStore,
):
    """Verify non-AI resumes never inject 'Software Engineer AI' into the embedding query."""
    spy_embedder = MagicMock(wraps=embedder)
    matcher = CVMatcher(vector_store=test_vector_store, embedder=spy_embedder)

    accounting_cv = (
        "Jordan Lee\n"
        "Senior Accountant with 6 years of experience in GAAP financial reporting, "
        "audit preparation, QuickBooks, and corporate tax compliance.\n"
        "Education: B.S. in Accounting, State University\n"
    )
    matcher.match_cv(accounting_cv, top_k=2)
    accounting_query = spy_embedder.embed_query.call_args[0][0]
    assert "Software Engineer AI" not in accounting_query
    assert "GAAP financial reporting" in accounting_query

    spy_embedder.embed_query.reset_mock()
    frontend_cv = (
        "Taylor Chen\n"
        "Frontend Developer focused on accessible UI engineering using React, TypeScript, and Next.js.\n"
    )
    matcher.match_cv(frontend_cv, top_k=2)
    frontend_query = spy_embedder.embed_query.call_args[0][0]
    assert "Software Engineer AI" not in frontend_query
    assert "React" in frontend_query
    assert "accessible UI engineering" in frontend_query


@pytest.mark.slow
def test_jobs_without_requirements_header_match_and_aggregate_skills(embedder: BGEM3Embedder):
    """Verify jobs lacking a requirements section still match and aggregate skills across all chunks."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_multi_chunk", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    chunks = [
        {
            "chunk_id": "job201_0",
            "job_id": "job201",
            "title": "Platform Developer",
            "company_name": "CloudScale",
            "location": "Austin, TX",
            "work_type": "Full-time",
            "experience_level": "Mid-Senior level",
            "remote_allowed": True,
            "section_type": "about",
            "section_title": "About the Role",
            "chunk_index": 0,
            "total_chunks_in_job": 2,
            "text": "Job Title: Platform Developer\nSection: About\n\nBuild internal tools using Python and FastAPI.",
            "content": "Build internal tools using Python and FastAPI.",
        },
        {
            "chunk_id": "job201_1",
            "job_id": "job201",
            "title": "Platform Developer",
            "company_name": "CloudScale",
            "location": "Austin, TX",
            "work_type": "Full-time",
            "experience_level": "Mid-Senior level",
            "remote_allowed": True,
            "section_type": "responsibilities",
            "section_title": "Responsibilities",
            "chunk_index": 1,
            "total_chunks_in_job": 2,
            "text": "Job Title: Platform Developer\nSection: Responsibilities\n\nDeploy containers with Docker and administer PostgreSQL.",
            "content": "Deploy containers with Docker and administer PostgreSQL.",
        },
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["text"] for c in chunks])
    store.upsert_chunks(chunks, dense_vecs, sparse_list)

    matcher = CVMatcher(vector_store=store, embedder=embedder)
    cv_text = "Backend Engineer with Python, FastAPI, and Docker."
    report = matcher.match_cv(cv_text, top_k=5)

    assert len(report.top_matches) == 1
    match = report.top_matches[0]
    assert match.job_id == "job201"
    assert match.required_skills == ["Docker", "FastAPI", "PostgreSQL", "Python"]
    assert match.matched_skills == ["Docker", "FastAPI", "Python"]
    assert match.missing_skills == ["PostgreSQL"]
    assert match.fit_percentage == 75.0


@pytest.mark.slow
def test_reranker_integration_and_fallback(
    embedder: BGEM3Embedder,
    test_vector_store: CareerPilotVectorStore,
):
    """Verify optional Stage-2 reranker runs when provided and falls back cleanly when omitted."""
    # Fallback when omitted
    matcher_no_rerank = CVMatcher(vector_store=test_vector_store, embedder=embedder, reranker=None)
    cv_text = (
        "Software Engineer with Python, PyTorch, Docker, Django, PostgreSQL, Redis.\n"
        "3 years of experience.\n"
    )
    report_no_rerank = matcher_no_rerank.match_cv(cv_text, top_k=5)
    assert len(report_no_rerank.top_matches) == 2
    assert all(m.rerank_score is None for m in report_no_rerank.top_matches)

    # Integration when provided
    mock_reranker = MagicMock()

    def fake_rerank(query, candidate_chunks, top_k=5, min_score=None, max_chunks_per_job=1):
        out = []
        for item in candidate_chunks:
            copy = dict(item)
            copy["rerank_score"] = 5.0 if copy["job_id"] == "job102" else -3.0
            out.append(copy)
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        return out[:top_k]

    mock_reranker.rerank.side_effect = fake_rerank
    matcher_with_rerank = CVMatcher(
        vector_store=test_vector_store,
        embedder=embedder,
        reranker=mock_reranker,
    )
    report_reranked = matcher_with_rerank.match_cv(cv_text, top_k=5)

    mock_reranker.rerank.assert_called_once()
    by_id = {m.job_id: m for m in report_reranked.top_matches}
    assert by_id["job102"].rerank_score == 5.0
    assert by_id["job101"].rerank_score == -3.0
    assert report_reranked.top_matches[0].job_id == "job102"


@pytest.mark.slow
def test_cv_matcher_metadata_filters(
    embedder: BGEM3Embedder,
    test_vector_store: CareerPilotVectorStore,
):
    """Verify location, remote_allowed, and experience_level filters narrow CV matches."""
    matcher = CVMatcher(vector_store=test_vector_store, embedder=embedder)
    cv_text = "Software Engineer skilled in Python, Django, PyTorch, Docker."

    remote_report = matcher.match_cv(cv_text, top_k=5, remote_allowed=True)
    assert [m.job_id for m in remote_report.top_matches] == ["job101"]

    ny_report = matcher.match_cv(
        cv_text,
        top_k=5,
        location="New York",
        remote_allowed=False,
        experience_level="Entry level",
    )
    assert [m.job_id for m in ny_report.top_matches] == ["job102"]


@pytest.mark.slow
def test_reranker_blend_scale_alignment(embedder: BGEM3Embedder):
    """Verify reranker score carries true 40% weight on the 0-100 scale alongside 60% fit_percentage."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_blend_scale", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    # Candidate has Python and Docker.
    # job_low_fit: 50.0% skill fit (Python matched, Go missing)
    # job_high_fit: 66.7% skill fit (Python & Docker matched, Rust missing)
    chunks = [
        {
            "chunk_id": "job_low_fit_0",
            "job_id": "job_low_fit",
            "title": "Systems Engineer",
            "company_name": "Alpha",
            "location": "Remote",
            "remote_allowed": True,
            "section_type": "requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Systems Engineer requiring Python and Go.",
            "content": "Requires Python and Go.",
        },
        {
            "chunk_id": "job_high_fit_0",
            "job_id": "job_high_fit",
            "title": "Platform Engineer",
            "company_name": "Beta",
            "location": "Remote",
            "remote_allowed": True,
            "section_type": "requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Platform Engineer requiring Python, Docker, and Rust.",
            "content": "Requires Python, Docker, and Rust.",
        },
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["text"] for c in chunks])
    store.upsert_chunks(chunks, dense_vecs, sparse_list)

    mock_reranker = MagicMock()

    def score_rerank(query, candidate_chunks, top_k=5, min_score=None, max_chunks_per_job=1):
        out = []
        for item in candidate_chunks:
            copy = dict(item)
            copy["rerank_score"] = 5.0 if copy["job_id"] == "job_low_fit" else -5.0
            out.append(copy)
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        return out[:top_k]

    mock_reranker.rerank.side_effect = score_rerank
    matcher = CVMatcher(vector_store=store, embedder=embedder, reranker=mock_reranker)

    report = matcher.match_cv("Software Engineer skilled in Python and Docker.", top_k=5)
    assert [m.job_id for m in report.top_matches] == ["job_low_fit", "job_high_fit"]
    assert report.top_matches[0].fit_percentage == 50.0
    assert report.top_matches[1].fit_percentage == 66.7


@pytest.mark.slow
def test_reranker_passage_prioritizes_requirements_over_about(embedder: BGEM3Embedder):
    """Verify reranker input orders requirements and responsibilities ahead of about boilerplate."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_rerank_order", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    chunks = [
        {
            "chunk_id": "job_order_0",
            "job_id": "job_order",
            "title": "Backend Engineer",
            "company_name": "OrderCorp",
            "location": "Remote",
            "remote_allowed": True,
            "section_type": "about",
            "section_title": "About Us",
            "chunk_index": 0,
            "total_chunks_in_job": 3,
            "text": "About boilerplate company culture and mission statement.",
            "content": "About boilerplate company culture and mission statement.",
        },
        {
            "chunk_id": "job_order_1",
            "job_id": "job_order",
            "title": "Backend Engineer",
            "company_name": "OrderCorp",
            "location": "Remote",
            "remote_allowed": True,
            "section_type": "responsibilities",
            "section_title": "Responsibilities",
            "chunk_index": 1,
            "total_chunks_in_job": 3,
            "text": "Responsibilities: build scalable Python microservices.",
            "content": "Responsibilities: build scalable Python microservices.",
        },
        {
            "chunk_id": "job_order_2",
            "job_id": "job_order",
            "title": "Backend Engineer",
            "company_name": "OrderCorp",
            "location": "Remote",
            "remote_allowed": True,
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 2,
            "total_chunks_in_job": 3,
            "text": "Requirements: Docker, Kubernetes, FastAPI.",
            "content": "Requirements: Docker, Kubernetes, FastAPI.",
        },
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["text"] for c in chunks])
    store.upsert_chunks(chunks, dense_vecs, sparse_list)

    captured_candidates: list[dict] = []
    mock_reranker = MagicMock()

    def capture_rerank(query, candidate_chunks, top_k=5, min_score=None, max_chunks_per_job=1):
        captured_candidates.extend(candidate_chunks)
        return [{**c, "rerank_score": 2.5} for c in candidate_chunks[:top_k]]

    mock_reranker.rerank.side_effect = capture_rerank
    matcher = CVMatcher(vector_store=store, embedder=embedder, reranker=mock_reranker)

    matcher.match_cv("Backend Engineer with Python, Docker, FastAPI.", top_k=5)
    assert len(captured_candidates) == 1
    passage = captured_candidates[0]["content"]
    req_idx = passage.index("Requirements:")
    resp_idx = passage.index("Responsibilities:")
    about_idx = passage.index("About boilerplate")
    assert req_idx < resp_idx < about_idx
    assert captured_candidates[0]["section_type"] == "requirements"
