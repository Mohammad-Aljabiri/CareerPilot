"""Unit and integration tests for CareerPilot embeddings and Qdrant vector store."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient, models

from careerpilot.embeddings import BGEM3Embedder
from careerpilot.vector_store import CareerPilotVectorStore, generate_point_id


@pytest.fixture(scope="module")
def embedder() -> BGEM3Embedder:
    """Fixture to provide a shared BGEM3Embedder instance."""
    return BGEM3Embedder(max_length=128)


@pytest.fixture
def memory_vector_store() -> CareerPilotVectorStore:
    """Fixture providing an in-memory vector store."""
    client = QdrantClient(":memory:")
    store = CareerPilotVectorStore(collection_name="test_jobs", client=client)
    store.init_collection(recreate=True, dense_dim=1024)
    return store


def test_generate_point_id():
    """Verify deterministic UUID generation from chunk_id."""
    id1 = generate_point_id("123_0")
    id2 = generate_point_id("123_0")
    id3 = generate_point_id("123_1")

    assert id1 == id2
    assert id1 != id3
    assert len(id1) == 36


@pytest.mark.slow
def test_embedder_shapes_and_types(embedder: BGEM3Embedder):
    """Verify dense vector dimensions and sparse lexical dictionary output."""
    texts = [
        "Senior Python Developer with FastAPI and Docker experience.",
        "Data Scientist specializing in Machine Learning and PyTorch.",
    ]
    dense_vecs, sparse_list = embedder.embed_texts(texts, batch_size=2)

    assert dense_vecs.shape == (2, 1024)
    assert len(sparse_list) == 2

    # Check sparse dictionary keys and values
    for sparse_dict in sparse_list:
        assert len(sparse_dict) > 0
        for k, v in sparse_dict.items():
            assert isinstance(k, int)
            assert isinstance(v, float)
            assert k >= 0


@pytest.mark.slow
def test_embed_query(embedder: BGEM3Embedder):
    """Verify single query embedding output."""
    dense, sparse = embedder.embed_query("Docker FastAPI Kubernetes")
    assert isinstance(dense, list)
    assert len(dense) == 1024
    assert isinstance(sparse, dict)
    assert len(sparse) > 0


@pytest.mark.slow
def test_vector_store_upsert_and_hybrid_search(
    embedder: BGEM3Embedder, memory_vector_store: CareerPilotVectorStore
):
    """Verify collection initialization, upserting, count, and hybrid retrieval with filtering."""
    chunks = [
        {
            "chunk_id": "job1_0",
            "job_id": "job1",
            "title": "Machine Learning Engineer",
            "company_name": "AI Corp",
            "location": "San Francisco, CA",
            "work_type": "Full-time",
            "experience_level": "Mid-Senior level",
            "remote_allowed": True,
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Job Title: Machine Learning Engineer\nSection: Requirements\n\nExperience with PyTorch, transformers, and LLM fine-tuning.",
            "content": "Experience with PyTorch, transformers, and LLM fine-tuning.",
        },
        {
            "chunk_id": "job2_0",
            "job_id": "job2",
            "title": "PHP Web Developer",
            "company_name": "Legacy Web LLC",
            "location": "Austin, TX",
            "work_type": "Part-time",
            "experience_level": "Entry level",
            "remote_allowed": False,
            "section_type": "requirements",
            "section_title": "Requirements",
            "chunk_index": 0,
            "total_chunks_in_job": 1,
            "text": "Job Title: PHP Web Developer\nSection: Requirements\n\nExperience with PHP, MySQL, and HTML.",
            "content": "Experience with PHP, MySQL, and HTML.",
        },
    ]

    texts = [c["text"] for c in chunks]
    dense_vecs, sparse_list = embedder.embed_texts(texts)

    # Upsert
    upserted = memory_vector_store.upsert_chunks(chunks, dense_vecs, sparse_list)
    assert upserted == 2
    assert memory_vector_store.count() == 2

    # Query for ML / PyTorch
    q_dense, q_sparse = embedder.embed_query("PyTorch machine learning LLM")
    results = memory_vector_store.search_hybrid(dense_query=q_dense, sparse_query=q_sparse, limit=5)

    assert len(results) > 0
    top_result = results[0]
    assert top_result.payload["job_id"] == "job1"
    assert top_result.payload["title"] == "Machine Learning Engineer"

    # Test payload filter: remote_allowed == True
    filter_remote = models.Filter(
        must=[
            models.FieldCondition(
                key="remote_allowed",
                match=models.MatchValue(value=True),
            )
        ]
    )
    filtered_results = memory_vector_store.search_hybrid(
        dense_query=q_dense,
        sparse_query=q_sparse,
        limit=5,
        filter_conditions=filter_remote,
    )
    assert len(filtered_results) == 1
    assert filtered_results[0].payload["job_id"] == "job1"


@pytest.mark.slow
def test_get_existing_point_ids_and_job_ids(
    embedder: BGEM3Embedder, memory_vector_store: CareerPilotVectorStore
):
    """Verify get_existing_point_ids and get_all_job_ids return correct sets."""
    chunks = [
        {
            "chunk_id": "job1_0",
            "job_id": "job1",
            "title": "Machine Learning Engineer",
            "company_name": "AI Corp",
            "content": "PyTorch ML",
        },
        {
            "chunk_id": "job2_0",
            "job_id": "job2",
            "title": "PHP Web Developer",
            "company_name": "Legacy Web LLC",
            "content": "PHP MySQL",
        },
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["content"] for c in chunks])
    memory_vector_store.upsert_chunks(chunks, dense_vecs, sparse_list)

    point_ids = memory_vector_store.get_existing_point_ids()
    assert len(point_ids) == 2
    assert generate_point_id("job1_0") in point_ids
    assert generate_point_id("job2_0") in point_ids

    job_ids = memory_vector_store.get_all_job_ids()
    assert job_ids == {"job1", "job2"}


def test_qdrant_client_env_resolution(monkeypatch):
    """Verify Qdrant client resolves QDRANT_URL from env and falls back to local path."""
    # 1. When QDRANT_URL is set in environment
    monkeypatch.setenv("QDRANT_URL", "http://fake-qdrant-server:6333")
    store = CareerPilotVectorStore(collection_name="test_env")
    assert store.client is not None

    # 2. When QDRANT_URL is unset, fallback to memory or path
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    store_local = CareerPilotVectorStore(collection_name="test_fallback")
    assert store_local.client is not None


def test_search_hybrid_prefetch_and_weights_alignment():
    """Verify search_hybrid aligns prefetch[0]=sparse, prefetch[1]=dense with weights=[sparse, dense]."""
    mock_client = MagicMock()
    mock_client.query_points.return_value = MagicMock(points=[])
    store = CareerPilotVectorStore(collection_name="test_align", client=mock_client)

    store.search_hybrid(
        dense_query=[0.1, 0.2],
        sparse_query={10: 0.9},
        limit=5,
        sparse_weight=3.0,
        dense_weight=1.0,
    )
    call_kwargs = mock_client.query_points.call_args.kwargs
    prefetch = call_kwargs["prefetch"]
    assert len(prefetch) == 2
    assert prefetch[0].using == "sparse"
    assert prefetch[1].using == "dense"
    assert isinstance(call_kwargs["query"], models.RrfQuery)
    assert call_kwargs["query"].rrf.weights == [3.0, 1.0]

    # 1:1 uses FusionQuery(RRF)
    store.search_hybrid(
        dense_query=[0.1, 0.2],
        sparse_query={10: 0.9},
        limit=5,
        sparse_weight=1.0,
        dense_weight=1.0,
    )
    eq_kwargs = mock_client.query_points.call_args.kwargs
    assert eq_kwargs["query"] == models.FusionQuery(fusion=models.Fusion.RRF)


@pytest.mark.slow
def test_get_chunks_by_job_ids_paginates_scroll(
    embedder: BGEM3Embedder, memory_vector_store: CareerPilotVectorStore
):
    """Verify get_chunks_by_job_ids follows next_page_offset across multiple scroll pages."""
    chunks = [
        {
            "chunk_id": f"jobA_{i}",
            "job_id": "jobA",
            "title": "Engineer A",
            "chunk_index": i,
            "total_chunks_in_job": 3,
            "content": f"Job A chunk {i} Python",
        }
        for i in range(3)
    ] + [
        {
            "chunk_id": f"jobB_{i}",
            "job_id": "jobB",
            "title": "Engineer B",
            "chunk_index": i,
            "total_chunks_in_job": 2,
            "content": f"Job B chunk {i} Docker",
        }
        for i in range(2)
    ]
    dense_vecs, sparse_list = embedder.embed_texts([c["content"] for c in chunks])
    memory_vector_store.upsert_chunks(chunks, dense_vecs, sparse_list)

    real_scroll = memory_vector_store.client.scroll
    scroll_offsets: list[object] = []

    def spy_scroll(*args, **kwargs):
        scroll_offsets.append(kwargs.get("offset"))
        return real_scroll(*args, **kwargs)

    memory_vector_store.client.scroll = spy_scroll
    result = memory_vector_store.get_chunks_by_job_ids(["jobA", "jobB"], limit=2)

    assert len(scroll_offsets) >= 3
    assert scroll_offsets[0] is None
    assert any(off is not None for off in scroll_offsets[1:])
    assert [c["chunk_id"] for c in result["jobA"]] == ["jobA_0", "jobA_1", "jobA_2"]
    assert [c["chunk_id"] for c in result["jobB"]] == ["jobB_0", "jobB_1"]
