"""Unit tests for CV Matcher and skills gap analysis engine."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient

from careerpilot.config import Settings
from careerpilot.cv_matcher import (
    CVMatcher,
    classify_job_seniority,
    compute_calibrated_fit,
    compute_seniority_factor,
    extract_skills,
    map_experience_level,
)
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
    """Verify online LLM profile extraction preserves acronyms and offline skips regex parsing."""
    import json

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.generate_json.return_value = json.dumps(
        {
            "candidate_name": "Samira Patel",
            "summary": "Multi-disciplinary engineer.",
            "technical_skills": ["Python"],
            "tools_and_frameworks": ["Docker"],
            "experience_level": "Mid-Senior level",
            "target_roles": [
                "AI Engineer",
                "ML Engineer",
                "NLP Engineer",
                "DevOps Engineer",
                "QA Engineer",
                "SRE",
                "UI/UX Designer",
                "Full-Stack Engineer",
            ],
        }
    )
    matcher = CVMatcher(vector_store=MagicMock(), embedder=MagicMock(), synthesizer=mock_synth)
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

    # Offline mode skips regex extraction entirely
    offline_matcher = CVMatcher(vector_store=MagicMock(), embedder=MagicMock(), offline=True)
    offline_profile = offline_matcher.build_candidate_profile(cv_text, filename="samira_resume.txt")
    assert offline_profile.candidate_name == "Samira"
    assert offline_profile.technical_skills == []
    assert offline_profile.tools_and_frameworks == []
    assert offline_profile.target_roles == []


def test_normalize_candidate_skills_maps_verbose_llm_names():
    """Verbose LLM skill strings normalize to canonical taxonomy names; unmatched originals stay."""
    from careerpilot.cv_matcher import normalize_candidate_skills

    raw = [
        "Hugging Face Transformers",
        "Retrieval-Augmented Generation (RAG)",
        "Scikit-learn",
        "Pydantic",
        "Retrieval evaluation",
        "Python",
    ]
    result = normalize_candidate_skills(raw)
    assert "Hugging Face" in result
    assert "RAG" in result
    assert "Scikit-Learn" in result
    assert "Python" in result
    # Unmatched strings preserved verbatim
    assert "Pydantic" in result
    assert "Retrieval evaluation" in result
    # Verbose aliases replaced by canonical names
    assert "Hugging Face Transformers" not in result
    assert "Retrieval-Augmented Generation (RAG)" not in result


def test_full_length_resume_preserves_end_skills_and_uses_cv_embed_max_length():
    """Full-length resume (>2,500 chars) must not truncate at 600 chars and must use cv_embed_max_length."""
    import json

    filler = (
        "Coordinated sprint planning, onboarding documentation, stakeholder alignment, "
        "code reviews, and quarterly release management across engineering squads. "
    ) * 20
    full_cv = (
        "--- Page 1 ---\n"
        f"Jordan Blake\n{filler}\n"
        "--- Page 2 ---\n"
        "Core Technical Skills: Rust, Kubernetes, Apache Kafka, Terraform\n"
    )
    assert len(full_cv) > 2500

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = ([0.0] * 1024, {})

    mock_point = SimpleNamespace(
        score=0.88,
        payload={
            "job_id": "j1",
            "chunk_id": "j1_0",
            "title": "Senior Rust Infrastructure Engineer",
            "company_name": "InfraCorp",
            "location": "Austin, TX",
            "job_posting_url": "https://www.linkedin.com/jobs/view/j1",
            "remote_allowed": True,
            "experience_level": "Mid-Senior level",
            "section_type": "requirements",
            "content": "Seeking Rust, Kubernetes, Kafka, Terraform, and Go expertise.",
        },
    )
    mock_store = MagicMock()
    mock_store.search_hybrid.return_value = [mock_point]
    mock_store.get_chunks_by_job_ids.return_value = {"j1": [mock_point.payload]}

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.generate_json.return_value = json.dumps(
        {
            "candidate_name": "Jordan Blake",
            "summary": "Systems engineer specializing in Rust and Kubernetes.",
            "technical_skills": ["Rust"],
            "tools_and_frameworks": ["Kubernetes", "Kafka", "Terraform"],
            "experience_level": "Mid-Senior level",
            "target_roles": ["Infrastructure Engineer"],
        }
    )

    custom_settings = Settings(cv_embed_max_length=2048)
    # 1. Online mode: full CV query sent with max_length=2048; end skills matched
    matcher = CVMatcher(
        vector_store=mock_store,
        embedder=mock_embedder,
        settings=custom_settings,
        synthesizer=mock_synth,
        offline=False,
    )
    report = matcher.match_cv(
        full_cv,
        top_k=5,
        locations=["Austin", "New York"],
        remote_allowed=True,
    )
    assert report.mode == "online"
    assert report.skills_evaluated is True
    assert report.filters_applied is True
    embed_args = mock_embedder.embed_query.call_args
    assert embed_args.kwargs["max_length"] == 2048
    assert "Rust, Kubernetes, Apache Kafka, Terraform" in embed_args.args[0]
    assert "--- Page 2 ---" not in embed_args.args[0]
    assert set(report.top_matches[0].matched_skills) == {"Kafka", "Kubernetes", "Rust", "Terraform"}
    assert "Go" in report.top_matches[0].missing_skills
    # Multi-location match-any Qdrant filter passed through
    q_filter = mock_store.search_hybrid.call_args.kwargs["filter_conditions"]
    assert q_filter is not None
    assert any(getattr(cond, "should", None) for cond in q_filter.must)

    # 2. Offline mode: full raw CV text still sent with max_length=2048, explicit filters kept,
    #    no skill-gap scores fabricated
    mock_embedder.embed_query.reset_mock()
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [{**mock_point.payload, "rerank_score": 2.5}]
    offline_matcher = CVMatcher(
        vector_store=mock_store,
        embedder=mock_embedder,
        reranker=mock_reranker,
        settings=custom_settings,
        offline=True,
    )
    offline_report = offline_matcher.match_cv(
        full_cv,
        top_k=5,
        locations=["Austin", "New York"],
        remote_allowed=True,
    )
    assert offline_report.mode == "offline"
    assert offline_report.skills_evaluated is False
    assert offline_report.filters_applied is True
    assert offline_report.common_missing_skills == []
    assert offline_report.top_matches[0].matched_skills == []
    assert offline_report.top_matches[0].missing_skills == []
    assert offline_report.top_matches[0].fit_percentage == 0.0
    offline_embed_args = mock_embedder.embed_query.call_args
    assert offline_embed_args.kwargs["max_length"] == 2048
    assert "Rust, Kubernetes, Apache Kafka, Terraform" in offline_embed_args.args[0]
    rerank_query = mock_reranker.rerank.call_args.kwargs["query"]
    assert rerank_query.startswith("Skills: ")
    for expected_skill in ("Kafka", "Kubernetes", "Rust", "Terraform"):
        assert expected_skill in rerank_query


def _online_synth(
    *,
    technical_skills: list[str],
    tools_and_frameworks: list[str] | None = None,
    years_of_experience: float | None = None,
    experience_level: str = "Mid-Senior level",
    education: list[str] | None = None,
    target_roles: list[str] | None = None,
    candidate_name: str | None = None,
) -> MagicMock:
    import json

    mock = MagicMock()
    mock.is_configured = True
    mock.generate_json.return_value = json.dumps(
        {
            "candidate_name": candidate_name,
            "summary": "Synthetic test candidate.",
            "technical_skills": technical_skills,
            "tools_and_frameworks": tools_and_frameworks or [],
            "years_of_experience": years_of_experience,
            "experience_level": experience_level,
            "education": education or [],
            "target_roles": target_roles or [],
        }
    )
    return mock


@pytest.mark.slow
def test_cv_matcher_profile_extraction(embedder: BGEM3Embedder, test_vector_store: CareerPilotVectorStore):
    """Verify build_candidate_profile correctly populates CandidateProfile."""
    synth = _online_synth(
        candidate_name="Alex Rivera",
        technical_skills=["Python", "PyTorch", "FastAPI"],
        tools_and_frameworks=["Docker", "Git", "Linux"],
        years_of_experience=4.0,
        experience_level="Associate",
        education=["B.S. in Computer Science."],
        target_roles=["Machine Learning Engineer"],
    )
    matcher = CVMatcher(
        vector_store=test_vector_store,
        embedder=embedder,
        synthesizer=synth,
        offline=False,
    )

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
    synth = _online_synth(
        technical_skills=["Python", "PyTorch"],
        tools_and_frameworks=["Docker"],
        years_of_experience=5.0,
        experience_level="Mid-Senior level",
        target_roles=["Machine Learning Engineer"],
    )
    matcher = CVMatcher(
        vector_store=test_vector_store,
        embedder=embedder,
        synthesizer=synth,
        offline=False,
    )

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

    synth = _online_synth(
        technical_skills=["Python", "FastAPI"],
        tools_and_frameworks=["Docker"],
        years_of_experience=3.0,
        experience_level="Associate",
        target_roles=["Backend Engineer"],
    )
    matcher = CVMatcher(vector_store=store, embedder=embedder, synthesizer=synth, offline=False)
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
    assert by_id["job_zero"].fit_display_pct == 0.0
    assert report.top_matches[0].job_id == "job_tech"
    assert report.top_matches[0].fit_percentage > 0.0
    assert report.top_matches[0].fit_display_pct > 0.0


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

    synth = _online_synth(
        technical_skills=["Python", "FastAPI"],
        tools_and_frameworks=["Docker"],
        experience_level="Mid-Senior level",
        target_roles=["Backend Engineer"],
    )
    matcher = CVMatcher(vector_store=store, embedder=embedder, synthesizer=synth, offline=False)
    cv_text = "Backend Engineer with Python, FastAPI, and Docker."
    report = matcher.match_cv(cv_text, top_k=5)

    assert len(report.top_matches) == 1
    match = report.top_matches[0]
    assert match.job_id == "job201"
    assert match.required_skills == ["Docker", "FastAPI", "PostgreSQL", "Python"]
    assert match.required_count == 4
    assert match.matched_skills == ["Docker", "FastAPI", "Python"]
    assert match.missing_skills == ["PostgreSQL"]
    assert match.fit_percentage == 50.0
    assert match.fit_display_pct == 75.0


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
    synth = _online_synth(
        technical_skills=["Python"],
        tools_and_frameworks=["Docker"],
        experience_level="Mid-Senior level",
        target_roles=["Software Engineer"],
    )
    matcher = CVMatcher(
        vector_store=store,
        embedder=embedder,
        reranker=mock_reranker,
        synthesizer=synth,
        offline=False,
    )

    report = matcher.match_cv("Software Engineer skilled in Python and Docker.", top_k=5)
    assert [m.job_id for m in report.top_matches] == ["job_low_fit", "job_high_fit"]
    assert report.top_matches[0].fit_percentage == 25.0
    assert report.top_matches[0].fit_display_pct == 50.0
    assert report.top_matches[1].fit_percentage == 40.0
    assert report.top_matches[1].fit_display_pct == 66.7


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


@pytest.mark.parametrize(
    ("exp_level", "title", "expected"),
    [
        ("Internship", "ML Intern", 0),
        ("Entry level", "AI Engineer", 1),
        ("Associate", "ML Engineer", 2),
        ("Mid-Senior level", "AI Engineer", 3),
        ("Director", "AI Lead", 4),
        ("", "Senior Machine Learning Engineer", 3),
        ("", "Sr. AI Software Engineer", 3),
        ("", "Lead Generative AI Engineer", 3),
        ("", "Engineering Manager, AI", 3),
        ("", "Staff ML Engineer", 4),
        ("", "Principal Machine Learning Engineer", 4),
        ("", "Head of AI", 4),
        ("", "Director of Data Science", 4),
        ("", "VP of Machine Learning", 4),
        ("Entry level", "Lead Generative AI Engineer", 3),
        ("Associate", "Senior Developer", 3),
        ("", "AI Engineer", None),
    ],
)
def test_classify_job_seniority_mapping(exp_level: str, title: str, expected: int | None):
    """Verify experience_level fields and title keywords map to ordinal seniority levels."""
    assert map_experience_level(exp_level or None) in (None, 0, 1, 2, 3, 4)
    assert classify_job_seniority(exp_level, title) == expected


def test_compute_seniority_factor_and_config_penalties():
    """Verify entry-level penalty rules and configurable penalty weights."""
    custom = Settings(
        cv_seniority_penalty_gap1=1.0,
        cv_seniority_penalty_gap2=0.3,
        cv_seniority_penalty_gap3=0.1,
    )
    # Internship, Entry, Associate -> no penalty for Entry level candidate
    assert compute_seniority_factor("Entry level", "Internship", "AI Intern", custom) == (1.0, "match")
    assert compute_seniority_factor("Entry level", "Entry level", "AI Engineer", custom) == (1.0, "match")
    assert compute_seniority_factor("Entry level", "Associate", "ML Engineer", custom) == (1.0, "match")
    assert compute_seniority_factor("Entry level", "", "AI Engineer", custom) == (1.0, "match")

    # Mid-Senior and senior/principal titles -> strong down-weight and stretch label
    assert compute_seniority_factor("Entry level", "Mid-Senior level", "AI Engineer", custom) == (0.3, "stretch")
    assert compute_seniority_factor("Entry level", "Entry level", "Senior AI Engineer", custom) == (0.3, "stretch")
    assert compute_seniority_factor("Entry level", "", "Principal ML Engineer", custom) == (0.1, "stretch")
    assert compute_seniority_factor("Entry level", "Director", "Director of AI", custom) == (0.1, "stretch")


def test_compute_calibrated_fit_shrinkage():
    """Verify shrinkage keeps small skill-count postings below 100% and zero-skill at 0%."""
    assert compute_calibrated_fit(0, 0, shrinkage_prior=2) == 0.0
    assert compute_calibrated_fit(0, 4, shrinkage_prior=2) == 0.0
    assert compute_calibrated_fit(4, 4, shrinkage_prior=2) == pytest.approx(66.6667, rel=1e-3)
    assert compute_calibrated_fit(3, 4, shrinkage_prior=2) == pytest.approx(50.0)
    assert compute_calibrated_fit(8, 10, shrinkage_prior=2) == pytest.approx(66.6667, rel=1e-3)


def test_cv_matcher_seniority_ordering_and_tiebreak_mocked():
    """Verify seniority-aware combined score ordering, fit tiebreak, and stretch preservation."""
    mock_store = MagicMock()
    mock_store.get_chunks_by_job_ids.return_value = {}
    mock_store.search_hybrid.return_value = [
        SimpleNamespace(
            score=0.95,
            payload={
                "chunk_id": "j_principal_0",
                "job_id": "j_principal",
                "title": "Principal Machine Learning Engineer",
                "company_name": "BigAI",
                "location": "Remote",
                "experience_level": "",
                "remote_allowed": True,
                "section_type": "requirements",
                "content": "Requires Python, PyTorch, LLM, RAG.",
            },
        ),
        SimpleNamespace(
            score=0.90,
            payload={
                "chunk_id": "j_senior_0",
                "job_id": "j_senior",
                "title": "Senior AI Engineer",
                "company_name": "MidAI",
                "location": "Remote",
                "experience_level": "Mid-Senior level",
                "remote_allowed": True,
                "section_type": "requirements",
                "content": "Requires Python, PyTorch, LLM, RAG.",
            },
        ),
        SimpleNamespace(
            score=0.70,
            payload={
                "chunk_id": "j_entry_low_fit_0",
                "job_id": "j_entry_low_fit",
                "title": "Junior AI Engineer",
                "company_name": "StartAI",
                "location": "Remote",
                "experience_level": "Entry level",
                "remote_allowed": True,
                "section_type": "requirements",
                "content": "Requires Python, PyTorch, Kubernetes, AWS, Terraform, Scala.",
            },
        ),
        SimpleNamespace(
            score=0.70,
            payload={
                "chunk_id": "j_entry_high_fit_0",
                "job_id": "j_entry_high_fit",
                "title": "Associate AI Engineer",
                "company_name": "LaunchAI",
                "location": "Remote",
                "experience_level": "Associate",
                "remote_allowed": True,
                "section_type": "requirements",
                "content": "Requires Python, PyTorch, LLM, RAG.",
            },
        ),
    ]

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = ([0.1] * 4, {1: 1.0})

    mock_reranker = MagicMock()

    def fake_rerank(query, candidate_chunks, top_k=5, min_score=None, max_chunks_per_job=1):
        scores = {
            "j_principal": 4.0,
            "j_senior": 3.5,
            "j_entry_low_fit": 1.0,
            "j_entry_high_fit": 1.0,
        }
        return [{**c, "rerank_score": scores[c["job_id"]]} for c in candidate_chunks[:top_k]]

    mock_reranker.rerank.side_effect = fake_rerank

    cfg = Settings(
        cv_candidate_pool_size=25,
        cv_fit_shrinkage_prior=2,
        cv_seniority_penalty_gap1=1.0,
        cv_seniority_penalty_gap2=0.25,
        cv_seniority_penalty_gap3=0.15,
    )
    import json

    mock_synth = MagicMock()
    mock_synth.is_configured = True
    mock_synth.generate_json.return_value = json.dumps(
        {
            "candidate_name": "Rami Haddad",
            "summary": "Junior AI Engineer",
            "technical_skills": ["Python", "PyTorch", "LLM", "RAG"],
            "tools_and_frameworks": [],
            "years_of_experience": 1,
            "experience_level": "Entry level",
            "target_roles": ["AI Engineer"],
        }
    )
    matcher = CVMatcher(
        vector_store=mock_store,
        embedder=mock_embedder,
        reranker=mock_reranker,
        settings=cfg,
        synthesizer=mock_synth,
        offline=False,
    )
    cv_text = (
        "Rami Haddad\nJunior AI Engineer\n"
        "Summary: 1 year of experience building Python, PyTorch, LLM, and RAG apps.\n"
        "Skills: Python, PyTorch, LLM, RAG.\n"
    )
    report = matcher.match_cv(cv_text, top_k=5)

    # Candidate pool requested >= 25
    assert mock_store.search_hybrid.call_args.kwargs["limit"] >= 100
    # Entry/Associate roles rank above penalized Senior/Principal; fit breaks tie between equal combined_score
    assert [m.job_id for m in report.top_matches] == [
        "j_entry_high_fit",
        "j_entry_low_fit",
        "j_senior",
        "j_principal",
    ]
    by_id = {m.job_id: m for m in report.top_matches}
    assert by_id["j_entry_high_fit"].seniority_match == "match"
    assert by_id["j_entry_low_fit"].seniority_match == "match"
    assert by_id["j_senior"].seniority_match == "stretch"
    assert by_id["j_principal"].seniority_match == "stretch"
    assert by_id["j_entry_high_fit"].required_count == 4
    assert by_id["j_entry_high_fit"].fit_percentage == 66.7
    assert by_id["j_entry_high_fit"].fit_display_pct == 100.0
    assert by_id["j_entry_low_fit"].required_count == 6
    assert by_id["j_entry_low_fit"].fit_percentage == 25.0
    assert by_id["j_entry_low_fit"].fit_display_pct == 33.3
