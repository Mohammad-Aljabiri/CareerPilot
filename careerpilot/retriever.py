"""Hybrid retrieval and reranking service for CareerPilot.

Orchestrates BGE-M3 dense + sparse embedding, Qdrant Reciprocal Rank Fusion (RRF),
BGE-Reranker-v2-m3 cross-encoder scoring, and citation generation with direct LinkedIn URLs.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field
from qdrant_client import models

from careerpilot.config import get_settings
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.reranker import BGEReranker
from careerpilot.vector_store import CareerPilotVectorStore

logger = logging.getLogger(__name__)


class SourceCitation(BaseModel):
    """Structured citation metadata for a grounded job excerpt."""

    chunk_id: str
    job_id: str
    title: str
    company_name: str
    location: str
    work_type: str | None = None
    experience_level: str | None = None
    remote_allowed: bool = False
    min_salary: float | None = None
    max_salary: float | None = None
    currency: str | None = None
    pay_period: str | None = None
    job_posting_url: str = Field(description="Direct URL to original LinkedIn job posting")
    application_url: str = Field(default="", description="Direct employer application URL if available")
    section_type: str = "general"
    section_title: str = ""
    content: str
    hybrid_score: float = Field(default=0.0, description="Initial RRF hybrid retrieval score")
    rerank_score: float | None = Field(default=None, description="Cross-encoder relevance logit score")


def normalize_locations(
    location: str | None = None,
    locations: list[str] | None = None,
) -> list[str]:
    """Combine single location and locations list into a deduplicated ordered list."""
    seen: set[str] = set()
    result: list[str] = []
    candidates: list[str] = []
    if location is not None:
        candidates.append(str(location))
    if locations:
        candidates.extend(str(item) for item in locations)
    for item in candidates:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


class RetrievalFilter(BaseModel):
    """Search filter criteria for targeted job retrieval."""

    location: str | None = None
    locations: list[str] | None = None
    remote_allowed: bool | None = None
    experience_level: str | None = None
    work_type: str | None = None
    section_type: str | None = None
    job_id: str | None = None


class RetrievalResponse(BaseModel):
    """Complete response returned by the CareerPilot hybrid retrieval service."""

    query: str
    total_candidates: int = Field(description="Total candidate chunks retrieved from vector store before reranking")
    citations: list[SourceCitation] = Field(default_factory=list, description="Top reranked citations")
    grounded_context: str = Field(description="Formatted context string with explicit citations ready for LLM generation")
    stage_latency: dict[str, float] | None = Field(default=None, description="Per-stage execution latency in milliseconds")


def build_qdrant_filter(filters: RetrievalFilter | dict[str, Any] | models.Filter | None) -> models.Filter | None:
    """Convert filter specifications into a valid Qdrant Filter object."""
    if filters is None:
        return None

    if isinstance(filters, models.Filter):
        return filters

    filter_dict = filters.model_dump(exclude_none=True) if isinstance(filters, RetrievalFilter) else dict(filters)
    must_conditions: list[models.Condition] = []

    if "remote_allowed" in filter_dict and filter_dict["remote_allowed"] is not None:
        must_conditions.append(
            models.FieldCondition(
                key="remote_allowed",
                match=models.MatchValue(value=bool(filter_dict["remote_allowed"])),
            )
        )

    for field in ("experience_level", "work_type", "section_type", "job_id"):
        val = filter_dict.get(field)
        if val:
            must_conditions.append(
                models.FieldCondition(
                    key=field,
                    match=models.MatchValue(value=str(val)),
                )
            )

    loc_list = normalize_locations(
        location=filter_dict.get("location"),
        locations=filter_dict.get("locations"),
    )
    if len(loc_list) == 1:
        must_conditions.append(
            models.FieldCondition(
                key="location",
                match=models.MatchText(text=loc_list[0]),
            )
        )
    elif len(loc_list) > 1:
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="location",
                        match=models.MatchText(text=loc),
                    )
                    for loc in loc_list
                ]
            )
        )

    if not must_conditions:
        return None

    return models.Filter(must=must_conditions)


def point_to_dict(point: models.ScoredPoint) -> dict[str, Any]:
    """Convert a Qdrant ScoredPoint into a normalized dictionary."""
    payload = dict(point.payload or {})
    payload["score"] = float(point.score) if point.score is not None else 0.0
    payload["hybrid_score"] = payload["score"]
    if "chunk_id" not in payload and point.id is not None:
        payload["chunk_id"] = str(point.id)
    return payload


def format_grounded_context(citations: list[SourceCitation]) -> str:
    """Format structured citations into a clean, markdown-grounded context block.

    Includes explicit [Source N] tags, job titles, companies, locations, salary info,
    and clickable LinkedIn URLs.
    """
    if not citations:
        return "No relevant job postings found in the knowledge base."

    blocks: list[str] = []
    for idx, cite in enumerate(citations, start=1):
        # Format salary string if available
        salary_str = ""
        if cite.min_salary is not None and cite.max_salary is not None:
            curr = cite.currency or "USD"
            period = f" / {cite.pay_period.lower()}" if cite.pay_period else ""
            salary_str = f" | Salary: {curr} {cite.min_salary:,.0f} - {cite.max_salary:,.0f}{period}"

        remote_str = "Remote" if cite.remote_allowed else "On-site"
        exp_str = f" | {cite.experience_level}" if cite.experience_level else ""
        work_str = f" | {cite.work_type}" if cite.work_type else ""

        sec_title = cite.section_title or cite.section_type.capitalize()
        url = cite.job_posting_url or "https://www.linkedin.com/jobs/"

        header = f"[{idx}] {cite.title} at {cite.company_name} ({cite.location} | {remote_str}{exp_str}{work_str}{salary_str})"
        url_line = f"URL: {url}"
        section_line = f"Section: {sec_title}"
        body = cite.content.strip()

        block = f"{header}\n{url_line}\n{section_line}\n\n{body}"
        blocks.append(block)

    return "\n\n---\n\n".join(blocks)


class CareerPilotRetriever:
    """Unified hybrid retrieval and reranking engine for CareerPilot."""

    def __init__(
        self,
        embedder: BGEM3Embedder | None = None,
        vector_store: CareerPilotVectorStore | None = None,
        reranker: BGEReranker | None = None,
        default_top_k: int | None = None,
        default_prefetch_limit: int | None = None,
        default_max_chunks_per_job: int | None = None,
        default_min_score: float | None = None,
        default_sparse_weight: float | None = None,
        default_dense_weight: float | None = None,
    ) -> None:
        self.settings = get_settings()
        self._embedder = embedder
        self._vector_store = vector_store
        self._reranker = reranker
        self.default_top_k = (
            default_top_k
            if default_top_k is not None
            else self.settings.rerank_top_k
        )
        self.default_prefetch_limit = (
            default_prefetch_limit
            if default_prefetch_limit is not None
            else self.settings.rerank_prefetch_limit
        )
        self.default_max_chunks_per_job = (
            default_max_chunks_per_job
            if default_max_chunks_per_job is not None
            else self.settings.rerank_max_chunks_per_job
        )
        self.default_min_score = default_min_score
        self.default_sparse_weight = (
            default_sparse_weight
            if default_sparse_weight is not None
            else self.settings.rrf_sparse_weight
        )
        self.default_dense_weight = (
            default_dense_weight
            if default_dense_weight is not None
            else self.settings.rrf_dense_weight
        )

    @property
    def embedder(self) -> BGEM3Embedder:
        """Lazy-initialize BGE-M3 embedder if not injected."""
        if self._embedder is None:
            self._embedder = BGEM3Embedder(
                model_name_or_path=self.settings.embedding_model_name,
            )
        return self._embedder

    @property
    def vector_store(self) -> CareerPilotVectorStore:
        """Lazy-initialize vector store if not injected."""
        if self._vector_store is None:
            self._vector_store = CareerPilotVectorStore(
                collection_name=self.settings.collection_name,
                qdrant_path=self.settings.qdrant_path,
                qdrant_url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
            )
        return self._vector_store

    @property
    def reranker(self) -> BGEReranker:
        """Lazy-initialize cross-encoder reranker if not injected."""
        if self._reranker is None:
            self._reranker = BGEReranker(
                model_name_or_path=self.settings.reranker_model_name,
                use_fp16=self.settings.rerank_use_fp16,
                max_length=self.settings.rerank_max_length,
            )
        return self._reranker

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        min_score: float | None = None,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        max_chunks_per_job: int | None = None,
        sparse_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> RetrievalResponse:
        """Execute hybrid search followed by cross-encoder reranking and citation formatting.

        Args:
            query: The user query string.
            top_k: Number of final reranked chunks to return (defaults to shipped config).
            prefetch_limit: Number of candidate chunks to fetch from Qdrant (defaults to shipped config).
            min_score: Minimum cross-encoder logit score threshold.
            filters: Optional metadata filters.
            max_chunks_per_job: Max chunks allowed per distinct job posting (defaults to shipped config).
            sparse_weight: Sparse RRF fusion weight (defaults to configured `rrf_sparse_weight`).
            dense_weight: Dense RRF fusion weight (defaults to configured `rrf_dense_weight`).

        Returns:
            RetrievalResponse: Structured citations, LLM-ready context, and per-stage latencies.
        """
        t_start = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        prefetch = prefetch_limit if prefetch_limit is not None else self.default_prefetch_limit
        cutoff = min_score if min_score is not None else self.default_min_score
        dedup = max_chunks_per_job if max_chunks_per_job is not None else self.default_max_chunks_per_job
        s_weight = sparse_weight if sparse_weight is not None else self.default_sparse_weight
        d_weight = dense_weight if dense_weight is not None else self.default_dense_weight

        # Step 1: Embed query into dense vector and sparse lexical dictionary
        t0 = time.perf_counter()
        dense_query, sparse_query = self.embedder.embed_query(query)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        # Step 2: Build Qdrant filter
        qdrant_filter = build_qdrant_filter(filters)

        # Step 3: Qdrant Hybrid Fusion Search (RRF)
        t1 = time.perf_counter()
        candidate_hits = self.vector_store.search_hybrid(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=prefetch,
            filter_conditions=qdrant_filter,
            sparse_weight=s_weight,
            dense_weight=d_weight,
        )
        search_ms = (time.perf_counter() - t1) * 1000.0

        if not candidate_hits:
            logger.info("Hybrid search returned 0 candidates for query '%s'", query)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RetrievalResponse(
                query=query,
                total_candidates=0,
                citations=[],
                grounded_context="No relevant job postings found in the knowledge base.",
                stage_latency={
                    "encoding_ms": round(enc_ms, 2),
                    "search_ms": round(search_ms, 2),
                    "rerank_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            )

        # Step 4: Cross-Encoder Reranking with job diversity
        t2 = time.perf_counter()
        reranked_chunks = self.reranker.rerank(
            query=query,
            candidate_chunks=candidate_hits,
            top_k=k,
            min_score=cutoff,
            max_chunks_per_job=dedup,
        )
        rerank_ms = (time.perf_counter() - t2) * 1000.0

        # Step 5: Convert to structured SourceCitation objects
        citations: list[SourceCitation] = []
        for chunk in reranked_chunks:
            # Safe extraction of attributes
            citation = SourceCitation(
                chunk_id=str(chunk.get("chunk_id") or chunk.get("id", "")),
                job_id=str(chunk.get("job_id", "")),
                title=str(chunk.get("title", "Untitled Role")),
                company_name=str(chunk.get("company_name", "Unknown Company")),
                location=str(chunk.get("location", "Not Specified")),
                work_type=chunk.get("work_type"),
                experience_level=chunk.get("experience_level"),
                remote_allowed=bool(chunk.get("remote_allowed", False)),
                min_salary=float(chunk["min_salary"]) if chunk.get("min_salary") is not None else None,
                max_salary=float(chunk["max_salary"]) if chunk.get("max_salary") is not None else None,
                currency=chunk.get("currency"),
                pay_period=chunk.get("pay_period"),
                job_posting_url=str(chunk.get("job_posting_url") or f"https://www.linkedin.com/jobs/view/{chunk.get('job_id', '')}"),
                application_url=str(chunk.get("application_url", "")),
                section_type=str(chunk.get("section_type", "general")),
                section_title=str(chunk.get("section_title", "")),
                content=str(chunk.get("content") or chunk.get("text", "")),
                hybrid_score=float(chunk.get("hybrid_score", 0.0)),
                rerank_score=float(chunk["rerank_score"]) if "rerank_score" in chunk else None,
            )
            citations.append(citation)

        # Step 6: Build LLM grounded context string
        grounded_context = format_grounded_context(citations)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RetrievalResponse(
            query=query,
            total_candidates=len(candidate_hits),
            citations=citations,
            grounded_context=grounded_context,
            stage_latency={
                "encoding_ms": round(enc_ms, 2),
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 20,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve candidate chunks using dense embeddings only."""
        dense_query, _ = self.embedder.embed_query(query)
        qdrant_filter = build_qdrant_filter(filters)
        hits = self.vector_store.search_dense(
            dense_query=dense_query,
            limit=top_k,
            filter_conditions=qdrant_filter,
        )
        return [point_to_dict(h) for h in hits]

    def retrieve_sparse(
        self,
        query: str,
        top_k: int = 20,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve candidate chunks using sparse lexical embeddings only."""
        _, sparse_query = self.embedder.embed_query(query)
        qdrant_filter = build_qdrant_filter(filters)
        hits = self.vector_store.search_sparse(
            sparse_query=sparse_query,
            limit=top_k,
            filter_conditions=qdrant_filter,
        )
        return [point_to_dict(h) for h in hits]

    def retrieve_hybrid_rrf(
        self,
        query: str,
        top_k: int | None = None,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        sparse_weight: float | None = None,
        dense_weight: float | None = None,
        max_chunks_per_job: int | None = None,
        prefetch_limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve candidate chunks using hybrid RRF fusion with optional distinct job deduplication."""
        k = top_k if top_k is not None else self.default_top_k
        dedup = max_chunks_per_job if max_chunks_per_job is not None else self.default_max_chunks_per_job
        s_weight = sparse_weight if sparse_weight is not None else self.default_sparse_weight
        d_weight = dense_weight if dense_weight is not None else self.default_dense_weight
        dense_query, sparse_query = self.embedder.embed_query(query)
        qdrant_filter = build_qdrant_filter(filters)
        search_limit = prefetch_limit or (max(k * 5, 50, self.default_prefetch_limit) if dedup < 100 else k)
        hits = self.vector_store.search_hybrid(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=search_limit,
            filter_conditions=qdrant_filter,
            sparse_weight=s_weight,
            dense_weight=d_weight,
        )
        raw_chunks = [point_to_dict(h) for h in hits]
        if dedup >= 100:
            return raw_chunks[:k]

        job_counts: dict[str, int] = {}
        deduped: list[dict[str, Any]] = []
        for c in raw_chunks:
            cid = str(c.get("chunk_id") or c.get("id", ""))
            jid = str(c.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
            cnt = job_counts.get(jid, 0)
            if cnt < dedup:
                job_counts[jid] = cnt + 1
                deduped.append(c)
                if len(deduped) >= k:
                    break
        return deduped

    def retrieve_hybrid_rrf_unweighted(
        self,
        query: str,
        top_k: int | None = None,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        max_chunks_per_job: int | None = None,
        prefetch_limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Explicit 1:1 unweighted hybrid RRF helper preserved for ablation baselines."""
        return self.retrieve_hybrid_rrf(
            query=query,
            top_k=top_k,
            filters=filters,
            sparse_weight=1.0,
            dense_weight=1.0,
            max_chunks_per_job=max_chunks_per_job,
            prefetch_limit=prefetch_limit,
        )

    def retrieve_hybrid_reranked(
        self,
        query: str,
        top_k: int = 20,
        prefetch_limit: int = 20,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        max_chunks_per_job: int = 100,
        sparse_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve candidate chunks using hybrid RRF fusion followed by cross-encoder reranking."""
        s_weight = sparse_weight if sparse_weight is not None else self.default_sparse_weight
        d_weight = dense_weight if dense_weight is not None else self.default_dense_weight
        dense_query, sparse_query = self.embedder.embed_query(query)
        qdrant_filter = build_qdrant_filter(filters)
        candidate_hits = self.vector_store.search_hybrid(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=max(top_k, prefetch_limit),
            filter_conditions=qdrant_filter,
            sparse_weight=s_weight,
            dense_weight=d_weight,
        )
        if not candidate_hits:
            return []
        return self.reranker.rerank(
            query=query,
            candidate_chunks=candidate_hits,
            top_k=top_k,
            max_chunks_per_job=max_chunks_per_job,
        )

    def retrieve_hybrid_reranked_timed(
        self,
        query: str,
        top_k: int = 20,
        prefetch_limit: int = 20,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        max_chunks_per_job: int = 100,
        sparse_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Retrieve candidates with per-stage latency measurement in milliseconds."""
        s_weight = sparse_weight if sparse_weight is not None else self.default_sparse_weight
        d_weight = dense_weight if dense_weight is not None else self.default_dense_weight
        t0 = time.perf_counter()
        dense_query, sparse_query = self.embedder.embed_query(query)
        t_enc = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        qdrant_filter = build_qdrant_filter(filters)
        candidate_hits = self.vector_store.search_hybrid(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=max(top_k, prefetch_limit),
            filter_conditions=qdrant_filter,
            sparse_weight=s_weight,
            dense_weight=d_weight,
        )
        t_search = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if not candidate_hits:
            return [], {
                "encoding_ms": round(t_enc, 2),
                "search_ms": round(t_search, 2),
                "rerank_ms": 0.0,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        reranked = self.reranker.rerank(
            query=query,
            candidate_chunks=candidate_hits,
            top_k=top_k,
            max_chunks_per_job=max_chunks_per_job,
        )
        t_rerank = (time.perf_counter() - t2) * 1000.0
        t_total = (time.perf_counter() - t0) * 1000.0

        return reranked, {
            "encoding_ms": round(t_enc, 2),
            "search_ms": round(t_search, 2),
            "rerank_ms": round(t_rerank, 2),
            "total_ms": round(t_total, 2),
        }

    def retrieve_ablation_candidates(
        self,
        query: str,
        top_k: int = 20,
        prefetch_limit: int = 25,
        filters: RetrievalFilter | dict[str, Any] | models.Filter | None = None,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Run all four retrieval ablation configurations for a query (explicit 1:1 RRF baseline by default)."""
        dense_query, sparse_query = self.embedder.embed_query(query)
        qdrant_filter = build_qdrant_filter(filters)

        dense_hits = self.vector_store.search_dense(
            dense_query=dense_query,
            limit=top_k,
            filter_conditions=qdrant_filter,
        )
        dense_res = [point_to_dict(h) for h in dense_hits]

        sparse_hits = self.vector_store.search_sparse(
            sparse_query=sparse_query,
            limit=top_k,
            filter_conditions=qdrant_filter,
        )
        sparse_res = [point_to_dict(h) for h in sparse_hits]

        hybrid_hits = self.vector_store.search_hybrid(
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=max(top_k, prefetch_limit),
            filter_conditions=qdrant_filter,
            sparse_weight=sparse_weight,
            dense_weight=dense_weight,
        )
        hybrid_res = [point_to_dict(h) for h in hybrid_hits[:top_k]]

        reranked_res = self.reranker.rerank(
            query=query,
            candidate_chunks=hybrid_hits,
            top_k=top_k,
            max_chunks_per_job=100,
        )

        return {
            "dense_only": dense_res,
            "sparse_only": sparse_res,
            "hybrid_rrf": hybrid_res,
            "hybrid_reranker": reranked_res,
        }
