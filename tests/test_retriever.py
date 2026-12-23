"""Unit and integration tests for CareerPilot hybrid retrieval and cross-encoder reranking."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from qdrant_client import QdrantClient, models

from careerpilot.config import Settings
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.reranker import BGEReranker, build_candidate_passage
from careerpilot.retriever import (
    CareerPilotRetriever,
    RetrievalFilter,
    RetrievalResponse,
    SourceCitation,
    build_qdrant_filter,
    format_grounded_context,
)
from careerpilot.vector_store import CareerPilotVectorStore


@pytest.fixture(scope="module")
def shared_embedder() -> BGEM3Embedder:
    """Shared module-scoped BGE-M3 embedder."""
    return BGEM3Embedder(max_length=128)


@pytest.fixture(scope="module")
def shared_reranker() -> BGEReranker:
    """Shared module-scoped BGE cross-encoder reranker."""
    return BGEReranker(max_length=128)


@pytest.fixture
def populated_vector_store(shared_embedder: BGEM3Embedder) -> CareerPilotVectorStore:
    """In-memory vector store populated with test job chunks."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_retrieval", client=client)
    store.init_collection(recreate=True, dense_dim=1024)

    test_chunks = [
        {
            "chunk_id": "chunk_ai_1",
            "job_id": "1001",
            "title": "Senior AI Engineer",
            "company_name": "Anthropic Tech",
            "location": "San Francisco, CA",
            "work_type": "Full-time",
            "experience_level": "Mid-Senior level",
            "remote_allowed": True,
            "min_salary": 180000.0,
            "max_salary": 240000.0,
            "currency": "USD",
            "pay_period": "YEARLY",
            "job_posting_url": "https://www.linkedin.com/jobs/view/1001",
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 2,
            "content": "Must have 4+ years of PyTorch experience, LLM fine-tuning, and RAG systems.",
        },
        {
            "chunk_id": "chunk_web_1",
            "job_id": "1002",
            "title": "Full Stack React Developer",
            "company_name": "WebFlow Systems",
            "location": "Austin, TX",
            "work_type": "Full-time",
            "experience_level": "Entry level",
            "remote_allowed": False,
            "min_salary": 80000.0,
            "max_salary": 105000.0,
            "currency": "USD",
            "pay_period": "YEARLY",
            "job_posting_url": "https://www.linkedin.com/jobs/view/1002",
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "content": "Strong frontend background in React, TypeScript, CSS, and modern web APIs.",
        },
        {
            "chunk_id": "chunk_data_1",
            "job_id": "1003",
            "title": "Data Engineer",
            "company_name": "CloudData Corp",
            "location": "New York, NY",
            "work_type": "Contract",
            "experience_level": "Associate",
            "remote_allowed": True,
            "min_salary": 120000.0,
            "max_salary": 150000.0,
            "currency": "USD",
            "pay_period": "YEARLY",
            "job_posting_url": "https://www.linkedin.com/jobs/view/1003",
            "section_type": "responsibilities",
            "section_title": "Key Responsibilities",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "content": "Build large-scale data pipelines using Apache Spark, Kafka, SQL, and Docker.",
        },
    ]

    dense_vecs, sparse_list = shared_embedder.embed_texts([c["content"] for c in test_chunks])
    store.upsert_chunks(
        chunks=test_chunks,
        dense_vectors=dense_vecs,
        sparse_vectors=sparse_list,
    )
    return store


def test_build_candidate_passage():
    """Verify rich candidate passage formatting with headers."""
    chunk = {
        "title": "ML Engineer",
        "company_name": "DeepMind",
        "section_title": "Qualifications",
        "content": "Requires strong Python and CUDA skills.",
    }
    passage = build_candidate_passage(chunk)
    assert "Job: ML Engineer at DeepMind" in passage
    assert "Section: Qualifications" in passage
    assert "Requires strong Python and CUDA skills." in passage


def test_build_qdrant_filter():
    """Verify conversion of RetrievalFilter to Qdrant models.Filter."""
    filters = RetrievalFilter(
        remote_allowed=True,
        experience_level="Mid-Senior level",
        location="San Francisco",
    )
    q_filter = build_qdrant_filter(filters)
    assert isinstance(q_filter, models.Filter)


def test_build_qdrant_filter_multiple_locations_match_any():
    """Multiple locations compile to a match-any should clause inside must."""
    from careerpilot.retriever import RetrievalFilter, build_qdrant_filter

    q_filter = build_qdrant_filter(
        RetrievalFilter(locations=["Austin", "New York"], remote_allowed=True)
    )
    assert q_filter is not None
    assert q_filter.must is not None
    nested = [c for c in q_filter.must if isinstance(c, models.Filter) and c.should]
    assert len(nested) == 1
    texts = [cond.match.text for cond in nested[0].should]
    assert texts == ["Austin", "New York"]
    assert len(q_filter.must) == 2

    # Empty filters return None
    assert build_qdrant_filter(None) is None
    assert build_qdrant_filter(RetrievalFilter()) is None


def test_format_grounded_context():
    """Verify markdown context formatting with citations and LinkedIn URLs."""
    citations = [
        SourceCitation(
            chunk_id="chunk_1",
            job_id="999",
            title="AI Researcher",
            company_name="OpenAI",
            location="San Francisco, CA",
            remote_allowed=True,
            min_salary=200000.0,
            max_salary=300000.0,
            currency="USD",
            pay_period="YEARLY",
            job_posting_url="https://www.linkedin.com/jobs/view/999",
            section_type="requirements",
            section_title="Requirements",
            content="5+ years in deep learning architectures.",
            hybrid_score=0.95,
            rerank_score=4.25,
        )
    ]
    formatted = format_grounded_context(citations)
    assert "[1] AI Researcher at OpenAI" in formatted
    assert "URL: https://www.linkedin.com/jobs/view/999" in formatted
    assert "Salary: USD 200,000 - 300,000 / yearly" in formatted
    assert "5+ years in deep learning architectures." in formatted

    # Empty citations test
    empty_res = format_grounded_context([])
    assert "No relevant job postings found" in empty_res


@pytest.mark.slow
def test_reranker_scoring_and_ordering(shared_reranker: BGEReranker):
    """Verify BGEReranker computes valid scores and sorts candidates descending."""
    candidates = [
        {
            "id": "1",
            "title": "Bakery Chef",
            "company_name": "Bakery Co",
            "content": "Bake breads, sourdough pastries, and cakes every morning.",
        },
        {
            "id": "2",
            "title": "AI Specialist",
            "company_name": "AI Labs",
            "content": "Build large language models, prompt engineering, and PyTorch deep neural networks.",
        },
    ]

    reranked = shared_reranker.rerank(
        query="PyTorch deep learning and LLMs",
        candidate_chunks=candidates,
        top_k=2,
    )

    assert len(reranked) == 2
    # The AI job should be ranked first with a significantly higher score
    assert reranked[0]["id"] == "2"
    assert reranked[0]["rerank_score"] > reranked[1]["rerank_score"]


@pytest.mark.slow
def test_reranker_min_score_cutoff(shared_reranker: BGEReranker):
    """Verify min_score filters out chunks below relevance threshold."""
    candidates = [
        {
            "id": "low_rel",
            "title": "Accountant",
            "company_name": "Tax LLC",
            "content": "Prepare quarterly corporate tax filings and spreadsheets.",
        }
    ]
    # Set high min_score threshold that unrelated accountant chunk cannot meet
    reranked = shared_reranker.rerank(
        query="Kubernetes container orchestration",
        candidate_chunks=candidates,
        top_k=5,
        min_score=5.0,
    )
    assert len(reranked) == 0


@pytest.mark.slow
def test_reranker_job_diversity(shared_reranker: BGEReranker):
    """Verify reranker diversity collapses multiple chunks from the same job."""
    candidates = [
        {"id": "c1", "job_id": "job_A", "title": "AI Intern", "content": "Python and PyTorch machine learning."},
        {"id": "c2", "job_id": "job_A", "title": "AI Intern", "content": "Machine learning and deep neural networks."},
        {"id": "c3", "job_id": "job_A", "title": "AI Intern", "content": "Machine learning models in production."},
        {"id": "c4", "job_id": "job_B", "title": "ML Engineer", "content": "Python, scikit-learn, and data science."},
        {"id": "c5", "job_id": "job_C", "title": "Data Scientist", "content": "Deep learning models with Python."},
    ]

    reranked = shared_reranker.rerank(
        query="Machine learning internship Python",
        candidate_chunks=candidates,
        top_k=3,
        max_chunks_per_job=1,
    )

    job_ids = [r["job_id"] for r in reranked]
    assert len(set(job_ids)) == 3
    assert "job_A" in job_ids
    assert "job_B" in job_ids
    assert "job_C" in job_ids


@pytest.mark.slow
def test_retriever_hybrid_and_citations(
    shared_embedder: BGEM3Embedder,
    shared_reranker: BGEReranker,
    populated_vector_store: CareerPilotVectorStore,
):
    """Verify end-to-end hybrid retrieval, reranking, and citation generation."""
    retriever = CareerPilotRetriever(
        embedder=shared_embedder,
        vector_store=populated_vector_store,
        reranker=shared_reranker,
        default_top_k=2,
        default_prefetch_limit=10,
    )

    response: RetrievalResponse = retriever.retrieve(
        query="PyTorch machine learning LLM fine-tuning",
        top_k=2,
    )

    assert response.total_candidates > 0
    assert len(response.citations) > 0
    top_citation = response.citations[0]

    assert top_citation.job_id == "1001"
    assert top_citation.title == "Senior AI Engineer"
    assert "https://www.linkedin.com/jobs/view/1001" in top_citation.job_posting_url
    assert top_citation.rerank_score is not None
    assert "Senior AI Engineer at Anthropic Tech" in response.grounded_context


@pytest.mark.slow
def test_retriever_with_filters(
    shared_embedder: BGEM3Embedder,
    shared_reranker: BGEReranker,
    populated_vector_store: CareerPilotVectorStore,
):
    """Verify retrieval with remote and location filters."""
    retriever = CareerPilotRetriever(
        embedder=shared_embedder,
        vector_store=populated_vector_store,
        reranker=shared_reranker,
    )

    # Filter for non-remote (Austin React role)
    response = retriever.retrieve(
        query="software developer",
        top_k=5,
        filters=RetrievalFilter(remote_allowed=False),
    )

    for cite in response.citations:
        assert cite.remote_allowed is False
        assert cite.title == "Full Stack React Developer"


def test_settings_reranker_and_rrf_defaults_and_overrides(monkeypatch):
    """Verify Settings defaults (max_length=192, RRF 3:1, auto FP16) and env overrides."""
    for var in (
        "RERANKER_MAX_LENGTH",
        "RERANK_MAX_LENGTH",
        "RERANKER_USE_FP16",
        "RERANK_USE_FP16",
        "RRF_SPARSE_WEIGHT",
        "RRF_DENSE_WEIGHT",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = Settings()
    assert defaults.rerank_max_length == 192
    assert defaults.rerank_use_fp16 is None
    assert defaults.rrf_sparse_weight == 3.0
    assert defaults.rrf_dense_weight == 1.0

    monkeypatch.setenv("RERANKER_MAX_LENGTH", "256")
    monkeypatch.setenv("RERANKER_USE_FP16", "false")
    monkeypatch.setenv("RRF_SPARSE_WEIGHT", "2.0")
    monkeypatch.setenv("RRF_DENSE_WEIGHT", "0.5")

    overridden = Settings()
    assert overridden.rerank_max_length == 256
    assert overridden.rerank_use_fp16 is False
    assert overridden.rrf_sparse_weight == 2.0
    assert overridden.rrf_dense_weight == 0.5


def test_reranker_fp16_auto_selection_cuda_vs_cpu(monkeypatch):
    """Verify BGEReranker enables FP16 only on CUDA SM >= 8.0 and keeps FP32 on SM < 8.0 or CPU."""
    mock_flag_cls = MagicMock()
    mock_flag_cls.return_value.model = None

    with patch("FlagEmbedding.FlagReranker", mock_flag_cls):
        # CUDA SM 7.5 (Turing, e.g. GTX 1660 SUPER) + use_fp16=None -> stays FP32
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.cuda.get_device_capability", lambda *_args: (7, 5))
        turing_reranker = BGEReranker()
        assert turing_reranker.device == "cuda"
        assert turing_reranker.use_fp16 is False
        assert turing_reranker.max_length == 192

        # CUDA SM 8.0+ (Ampere+) + use_fp16=None -> FP16 enabled
        monkeypatch.setattr("torch.cuda.get_device_capability", lambda *_args: (8, 0))
        ampere_reranker = BGEReranker()
        assert ampere_reranker.device == "cuda"
        assert ampere_reranker.use_fp16 is True
        assert ampere_reranker.max_length == 192

        # Explicit override on SM 8.6 -> FP32 preserved
        monkeypatch.setattr("torch.cuda.get_device_capability", lambda *_args: (8, 6))
        ampere_fp32_reranker = BGEReranker(use_fp16=False)
        assert ampere_fp32_reranker.device == "cuda"
        assert ampere_fp32_reranker.use_fp16 is False

        # CPU fallback + use_fp16=None -> FP32 preserved
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)
        cpu_reranker = BGEReranker()
        assert cpu_reranker.device == "cpu"
        assert cpu_reranker.use_fp16 is False
        assert cpu_reranker.max_length == 192


def test_retriever_weighted_rrf_propagation_and_unweighted_helper(monkeypatch):
    """Verify weighted 3:1 RRF propagates in production helpers while 1:1 ablation remains explicit."""
    for var in ("RRF_SPARSE_WEIGHT", "RRF_DENSE_WEIGHT"):
        monkeypatch.delenv(var, raising=False)

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = ([0.1] * 1024, {1: 0.5})

    mock_store = MagicMock()
    mock_store.search_hybrid.return_value = []
    mock_store.search_dense.return_value = []
    mock_store.search_sparse.return_value = []

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []

    retriever = CareerPilotRetriever(
        embedder=mock_embedder,
        vector_store=mock_store,
        reranker=mock_reranker,
    )

    retriever.retrieve("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 3.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0

    retriever.retrieve_hybrid_rrf("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 3.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0

    retriever.retrieve_hybrid_reranked("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 3.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0

    retriever.retrieve_hybrid_reranked_timed("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 3.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0

    # Explicit 1:1 ablation helpers
    retriever.retrieve_hybrid_rrf_unweighted("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 1.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0

    retriever.retrieve_ablation_candidates("python backend")
    assert mock_store.search_hybrid.call_args.kwargs["sparse_weight"] == 1.0
    assert mock_store.search_hybrid.call_args.kwargs["dense_weight"] == 1.0
