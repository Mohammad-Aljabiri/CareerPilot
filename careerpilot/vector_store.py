"""Qdrant vector store management and indexing for CareerPilot."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

logger = logging.getLogger(__name__)


def generate_point_id(chunk_id: str) -> str:
    """Generate a deterministic UUID string from a chunk_id for Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class CareerPilotVectorStore:
    """Vector store client handling Qdrant collection setup, payload indexes, and upsert."""

    INDEXED_PAYLOAD_FIELDS: ClassVar[dict[str, models.PayloadSchemaType]] = {
        "location": models.PayloadSchemaType.KEYWORD,
        "remote_allowed": models.PayloadSchemaType.BOOL,
        "experience_level": models.PayloadSchemaType.KEYWORD,
        "work_type": models.PayloadSchemaType.KEYWORD,
        "section_type": models.PayloadSchemaType.KEYWORD,
        "job_id": models.PayloadSchemaType.KEYWORD,
    }

    def __init__(
        self,
        collection_name: str = "career_pilot_jobs",
        qdrant_path: str | Path | None = None,
        qdrant_url: str | None = None,
        api_key: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name

        if client is not None:
            self.client = client
        else:
            # Configurable via environment variable QDRANT_URL, falling back to local path mode only if unset
            resolved_url = qdrant_url if qdrant_url is not None else os.getenv("QDRANT_URL")
            if resolved_url:
                resolved_url = resolved_url.strip() or None
            resolved_api_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY")

            if resolved_url:
                logger.info("Initializing Qdrant client in server mode (URL: %s)", resolved_url)
                self.client = QdrantClient(url=resolved_url, api_key=resolved_api_key)
            elif qdrant_path:
                path_obj = Path(qdrant_path)
                path_obj.mkdir(parents=True, exist_ok=True)
                logger.info("Initializing Qdrant client in local embedded mode (Path: %s)", path_obj)
                self.client = QdrantClient(path=str(path_obj))
            else:
                resolved_path = os.getenv("QDRANT_PATH")
                if resolved_path:
                    path_obj = Path(resolved_path)
                    path_obj.mkdir(parents=True, exist_ok=True)
                    logger.info("Initializing Qdrant client in local embedded mode (Path: %s)", path_obj)
                    self.client = QdrantClient(path=str(path_obj))
                else:
                    self.client = QdrantClient(":memory:")

    def get_existing_point_ids(self, collection_name: str | None = None) -> set[str]:
        """Fetch all point IDs currently indexed in the collection for resumable ingestion."""
        target = collection_name or self.collection_name
        if not self.collection_exists(target):
            return set()

        existing_ids: set[str] = set()
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=target,
                limit=2000,
                with_payload=False,
                with_vectors=False,
                offset=offset,
            )
            for r in records:
                existing_ids.add(str(r.id))
            if next_offset is None:
                break
            offset = next_offset

        return existing_ids

    def get_all_job_ids(self, collection_name: str | None = None) -> set[str]:
        """Extract set of unique job_ids from all points in the collection for verification."""
        target = collection_name or self.collection_name
        if not self.collection_exists(target):
            return set()

        job_ids: set[str] = set()
        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=target,
                limit=2000,
                with_payload=["job_id"],
                with_vectors=False,
                offset=offset,
            )
            for r in records:
                if r.payload and "job_id" in r.payload:
                    job_ids.add(str(r.payload["job_id"]))
            if next_offset is None:
                break
            offset = next_offset

        return job_ids

    def get_chunks_by_job_ids(
        self,
        job_ids: list[str],
        collection_name: str | None = None,
        limit: int = 256,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch all indexed chunk payloads belonging to the specified job_ids."""
        unique_ids = sorted({str(jid) for jid in job_ids if jid})
        if not unique_ids:
            return {}

        target = collection_name or self.collection_name
        chunks_by_job: dict[str, list[dict[str, Any]]] = {jid: [] for jid in unique_ids}
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="job_id",
                    match=models.MatchAny(any=unique_ids),
                )
            ]
        )

        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=target,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for rec in records:
                payload = dict(rec.payload or {})
                jid = str(payload.get("job_id", ""))
                if jid in chunks_by_job:
                    chunks_by_job[jid].append(payload)
            if next_offset is None:
                break
            offset = next_offset

        for chunks in chunks_by_job.values():
            chunks.sort(key=lambda c: int(c.get("chunk_index", 0) or 0))
        return chunks_by_job

    def close(self) -> None:
        """Safely close QdrantClient connection if available."""
        if hasattr(self, "client") and self.client is not None:
            try:
                self.client.close()
            except (OSError, RuntimeError, ValueError) as exc:
                logger.debug("Error closing QdrantClient: %s", exc)

    def collection_exists(self, name: str | None = None) -> bool:
        """Check if target collection exists."""
        target = name or self.collection_name
        collections = self.client.get_collections().collections
        return any(c.name == target for c in collections)

    def init_collection(
        self,
        collection_name: str | None = None,
        recreate: bool = False,
        dense_dim: int = 1024,
    ) -> None:
        """Create or verify the Qdrant collection with dense + sparse vector support and payload indexes."""
        target = collection_name or self.collection_name

        exists = self.collection_exists(target)
        if exists:
            if recreate:
                logger.info("Recreating collection '%s'...", target)
                self.client.delete_collection(collection_name=target)
            else:
                logger.info("Collection '%s' already exists. Skipping recreation.", target)
                return

        logger.info("Creating collection '%s' (dense: %d dims, sparse: IDF modifier)...", target, dense_dim)
        self.client.create_collection(
            collection_name=target,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        # Create payload indexes for fast filtering
        for field_name, field_type in self.INDEXED_PAYLOAD_FIELDS.items():
            try:
                self.client.create_payload_index(
                    collection_name=target,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except (ApiException, ResponseHandlingException, OSError, RuntimeError, ValueError) as e:
                logger.debug("Payload index creation note for '%s': %s", field_name, e)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        dense_vectors: np.ndarray | list[list[float]],
        sparse_vectors: list[dict[int, float]],
        batch_size: int = 128,
    ) -> int:
        """Upsert a batch of chunks with dense and sparse vectors and full metadata payload.

        Returns:
            Number of points successfully upserted.
        """
        if not chunks:
            return 0

        total_points = len(chunks)
        points: list[models.PointStruct] = []

        for i, chunk in enumerate(chunks):
            chunk_id = str(chunk.get("chunk_id", f"chunk_{i}"))
            point_id = generate_point_id(chunk_id)

            dense_vec = dense_vectors[i]
            if isinstance(dense_vec, np.ndarray):
                dense_list = dense_vec.tolist()
            else:
                dense_list = list(dense_vec)

            sparse_dict = sparse_vectors[i] if i < len(sparse_vectors) else {}
            sparse_indices = list(sparse_dict.keys())
            sparse_values = [float(v) for v in sparse_dict.values()]

            # Payload copies all metadata and raw content
            payload = {
                "chunk_id": chunk_id,
                "job_id": str(chunk.get("job_id", "")),
                "title": chunk.get("title", ""),
                "company_name": chunk.get("company_name", ""),
                "location": chunk.get("location", ""),
                "work_type": chunk.get("work_type", ""),
                "experience_level": chunk.get("experience_level", ""),
                "remote_allowed": bool(chunk.get("remote_allowed", False)),
                "min_salary": chunk.get("min_salary"),
                "max_salary": chunk.get("max_salary"),
                "currency": chunk.get("currency"),
                "pay_period": chunk.get("pay_period"),
                "job_posting_url": chunk.get("job_posting_url", ""),
                "application_url": chunk.get("application_url", ""),
                "section_type": chunk.get("section_type", "general"),
                "section_title": chunk.get("section_title", ""),
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "total_chunks_in_job": int(chunk.get("total_chunks_in_job", 1)),
                "content": chunk.get("content", ""),
            }

            point = models.PointStruct(
                id=point_id,
                vector={
                    "dense": dense_list,
                    "sparse": models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                },
                payload=payload,
            )
            points.append(point)

        # Batch upsert points
        for start_idx in range(0, len(points), batch_size):
            end_idx = min(start_idx + batch_size, len(points))
            batch = points[start_idx:end_idx]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )

        return total_points

    def count(self) -> int:
        """Return total number of points in collection."""
        res = self.client.count(collection_name=self.collection_name)
        return res.count

    def search_dense(
        self,
        dense_query: list[float] | np.ndarray,
        limit: int = 10,
        filter_conditions: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Perform dense vector search with optional filtering."""
        dense_list = dense_query.tolist() if isinstance(dense_query, np.ndarray) else list(dense_query)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_list,
            using="dense",
            query_filter=filter_conditions,
            limit=limit,
        )
        return results.points

    def search_sparse(
        self,
        sparse_query: dict[int, float],
        limit: int = 10,
        filter_conditions: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Perform sparse lexical vector search with optional filtering."""
        sparse_indices = [int(k) for k in sparse_query]
        sparse_values = [float(v) for v in sparse_query.values()]
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=sparse_indices,
                values=sparse_values,
            ),
            using="sparse",
            query_filter=filter_conditions,
            limit=limit,
        )
        return results.points

    def search_hybrid(
        self,
        dense_query: list[float],
        sparse_query: dict[int, float],
        limit: int = 10,
        filter_conditions: models.Filter | None = None,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> list[models.ScoredPoint]:
        """Perform hybrid search (dense + sparse fusion) with optional filtering and RRF weighting.

        Uses Qdrant's prefetch and reciprocal rank fusion (RRF) with configurable sparse:dense weights.
        """
        sparse_indices = list(sparse_query.keys())
        sparse_values = [float(v) for v in sparse_query.values()]

        prefetch = [
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_indices,
                    values=sparse_values,
                ),
                using="sparse",
                filter=filter_conditions,
                limit=limit * 2,
            ),
            models.Prefetch(
                query=dense_query,
                using="dense",
                filter=filter_conditions,
                limit=limit * 2,
            ),
        ]

        if sparse_weight == 1.0 and dense_weight == 1.0:
            query_obj = models.FusionQuery(fusion=models.Fusion.RRF)
        else:
            query_obj = models.RrfQuery(
                rrf=models.Rrf(weights=[float(sparse_weight), float(dense_weight)])
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=query_obj,
            limit=limit,
        )

        return results.points
