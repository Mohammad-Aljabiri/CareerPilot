"""FastAPI backend application for CareerPilot."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from careerpilot.config import get_settings, resolve_runtime_mode
from careerpilot.cv_matcher import CVMatcher, CVMatchReport
from careerpilot.cv_parser import CVParser
from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.retriever import (
    CareerPilotRetriever,
    RetrievalFilter,
    RetrievalResponse,
    SourceCitation,
    normalize_locations,
)
from careerpilot.router import (
    ANALYTICS_TOOL_NAMES,
    QueryIntent,
    TriModalRouter,
    normalize_qdrant_experience_level,
)
from careerpilot.vector_store import CareerPilotVectorStore

logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(
    title=settings.project_name,
    description="CareerPilot intelligent career assistant & job search backend API",
    version=settings.version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global service singletons (lazily initialized with lock protection)
_singleton_lock = threading.RLock()
_health_cache_lock = threading.Lock()
_health_counts_cache: tuple[int | None, int | None] | None = None
_health_counts_expires_at: float = 0.0

_router: TriModalRouter | None = None
_pandas_engine: PandasAnalyticsEngine | None = None
_retriever: CareerPilotRetriever | None = None
_cv_matcher: CVMatcher | None = None
_gemini_synthesizer: GeminiSynthesizer | None = None


def get_router() -> TriModalRouter:
    global _router
    if _router is None:
        with _singleton_lock:
            if _router is None:
                _router = TriModalRouter(synthesizer=get_gemini_synthesizer())
    return _router


def get_pandas_engine() -> PandasAnalyticsEngine:
    global _pandas_engine
    if _pandas_engine is None:
        with _singleton_lock:
            if _pandas_engine is None:
                _pandas_engine = PandasAnalyticsEngine()
    return _pandas_engine


def get_retriever() -> CareerPilotRetriever:
    global _retriever
    if _retriever is None:
        with _singleton_lock:
            if _retriever is None:
                _retriever = CareerPilotRetriever()
    return _retriever


def get_cv_matcher() -> CVMatcher:
    global _cv_matcher
    if _cv_matcher is None:
        with _singleton_lock:
            if _cv_matcher is None:
                retriever = get_retriever()
                _cv_matcher = CVMatcher(
                    vector_store=retriever.vector_store,
                    embedder=retriever.embedder,
                    reranker=retriever.reranker,
                    synthesizer=get_gemini_synthesizer(),
                )
    return _cv_matcher


def get_gemini_synthesizer() -> GeminiSynthesizer:
    global _gemini_synthesizer
    if _gemini_synthesizer is None:
        with _singleton_lock:
            if _gemini_synthesizer is None:
                _gemini_synthesizer = GeminiSynthesizer()
    return _gemini_synthesizer


def _probe_index_counts() -> tuple[int | None, int | None]:
    """Query Qdrant for indexed unique jobs and chunks with safe fallback if unreachable."""
    active_settings = get_settings()
    fallback_jobs: int | None = None
    try:
        df = get_pandas_engine().df
        if not df.empty:
            fallback_jobs = len(df)
    except (OSError, ValueError, KeyError):
        fallback_jobs = None

    probe_store: CareerPilotVectorStore | None = None
    owns_probe_store = False
    try:
        if _retriever is not None and _retriever._vector_store is not None:
            store = _retriever._vector_store
        elif active_settings.qdrant_url:
            probe_client = QdrantClient(
                url=active_settings.qdrant_url,
                api_key=active_settings.qdrant_api_key,
                timeout=1.5,
            )
            probe_store = CareerPilotVectorStore(
                collection_name=active_settings.collection_name,
                client=probe_client,
            )
            owns_probe_store = True
            store = probe_store
        else:
            store = get_retriever().vector_store

        if not store.collection_exists(active_settings.collection_name):
            return fallback_jobs, None

        chunk_count = int(store.count())
        job_ids = store.get_all_job_ids(active_settings.collection_name)
        job_count = len(job_ids) if job_ids else fallback_jobs
        return job_count, chunk_count
    except (
        ApiException,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        logger.debug("Qdrant unreachable during health check: %s", exc)
        return fallback_jobs, None
    finally:
        if owns_probe_store and probe_store is not None:
            probe_store.close()


def _get_index_counts() -> tuple[int | None, int | None]:
    """Return cached (indexed_jobs, indexed_chunks) counts for /health."""
    global _health_counts_cache, _health_counts_expires_at
    now = time.monotonic()
    with _health_cache_lock:
        if _health_counts_cache is not None and now < _health_counts_expires_at:
            return _health_counts_cache

    counts = _probe_index_counts()
    ttl = 60.0 if counts[1] is not None else 15.0
    with _health_cache_lock:
        _health_counts_cache = counts
        _health_counts_expires_at = time.monotonic() + ttl
    return counts


# ---------------------------------------------------------
# Schemas
# ---------------------------------------------------------

class HealthResponse(BaseModel):
    """Schema for service health check response."""

    status: str = Field(description="Operational status", json_schema_extra={"example": "healthy"})
    service: str = Field(description="Service name", json_schema_extra={"example": "CareerPilot"})
    version: str = Field(description="Service version", json_schema_extra={"example": "0.1.0"})
    indexed_jobs: int | None = Field(
        default=None,
        description="Number of indexed job postings (or cleaned dataset fallback if Qdrant is unreachable)",
        json_schema_extra={"example": 6804},
    )
    indexed_chunks: int | None = Field(
        default=None,
        description="Number of indexed chunks in Qdrant (None if Qdrant is unreachable)",
        json_schema_extra={"example": 35963},
    )
    mode: Literal["online", "offline"] = Field(
        default="online",
        description="Current runtime mode: online (LLM tool calling) or offline (hybrid search + reranker)",
    )
    llm_configured: bool = Field(
        default=False,
        description="Whether a Gemini API key is configured",
    )
    offline_mode: bool = Field(
        default=False,
        description="Whether runtime is operating in offline mode",
    )
    offline_reason: str | None = Field(
        default=None,
        description="Reason for offline mode when active (offline_env, missing_api_key)",
    )


class SampleRequest(BaseModel):
    """Schema for sample request."""

    message: str = Field(..., description="Message string", max_length=1000)


class SampleResponse(BaseModel):
    """Schema for sample response."""

    status: str = Field(description="Result status", json_schema_extra={"example": "success"})
    echo: str = Field(description="Echoed message")


class SearchRequest(BaseModel):
    """Request schema for direct hybrid search and reranking."""

    query: str = Field(..., description="Job search or domain query", min_length=2, max_length=500)
    top_k: int = Field(
        default_factory=lambda: get_settings().rerank_top_k,
        ge=1,
        le=50,
        description="Final number of reranked results",
    )
    prefetch_limit: int = Field(
        default_factory=lambda: get_settings().rerank_prefetch_limit,
        ge=1,
        le=100,
        description="Candidate chunks fetched via hybrid fusion",
    )
    max_chunks_per_job: int = Field(
        default_factory=lambda: get_settings().rerank_max_chunks_per_job,
        ge=1,
        le=10,
        description="Max chunks per distinct job posting",
    )
    min_score: float | None = Field(default=None, description="Optional minimum cross-encoder score cutoff")
    location: str | None = Field(default=None, description="Location filter")
    locations: list[str] | None = Field(default=None, description="Match-any location filters")
    remote_allowed: bool | None = Field(default=None, description="Remote work filter")
    experience_level: str | None = Field(default=None, description="Experience level filter")
    work_type: str | None = Field(default=None, description="Employment type filter")
    section_type: str | None = Field(default=None, description="Target section filter (e.g. requirements)")


class UnifiedQueryRequest(BaseModel):
    """Request schema for tri-modal query processing."""

    query: str = Field(..., description="User prompt, statistical query, or CV text", min_length=2, max_length=5000)
    has_file_attachment: bool = Field(default=False, description="Flag indicating document attachment")
    file_name: str | None = Field(default=None, description="Optional attachment filename")
    location: str | None = Field(default=None, description="Optional location filter")
    locations: list[str] | None = Field(default=None, description="Optional match-any location filters")
    remote_allowed: bool | None = Field(default=None, description="Optional remote filter")
    experience_level: str | None = Field(default=None, description="Optional experience level filter")
    top_k: int = Field(
        default_factory=lambda: get_settings().rerank_top_k,
        ge=1,
        le=50,
        description="Max results",
    )


class UnifiedQueryResponse(BaseModel):
    """Response schema for tri-modal routed query execution."""

    query: str
    intent: QueryIntent
    confidence: float
    reasoning: str
    target_engine: str
    summary: str
    citations: list[SourceCitation] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    mode: Literal["online", "offline"] = "online"
    offline_reason: str | None = None
    filters_applied: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)


class CVMatchRequest(BaseModel):
    """Request schema for direct CV text matching."""

    text: str = Field(..., description="Resume text or skills summary", min_length=10)
    top_k: int = Field(default=5, ge=1, le=20, description="Max job matches")
    remote_only: bool = Field(default=False, description="Filter for remote roles")
    section_filter: str | None = Field(default=None, description="Optional target section filter")
    location: str | None = Field(default=None, description="Optional location filter")
    locations: list[str] | None = Field(default=None, description="Optional match-any location filters")
    experience_level: str | None = Field(default=None, description="Optional experience level filter")


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check() -> dict[str, Any]:
    """Basic health-check endpoint confirming service availability, index counts, and runtime mode."""
    indexed_jobs, indexed_chunks = _get_index_counts()
    llm_configured = get_gemini_synthesizer().is_configured
    mode, offline_reason = resolve_runtime_mode(llm_configured=llm_configured)
    return {
        "status": "healthy",
        "service": settings.project_name,
        "version": settings.version,
        "indexed_jobs": indexed_jobs,
        "indexed_chunks": indexed_chunks,
        "mode": mode,
        "llm_configured": llm_configured,
        "offline_mode": mode == "offline",
        "offline_reason": offline_reason,
    }


@app.get("/api/v1/sample", response_model=SampleResponse)
def get_sample() -> dict[str, Any]:
    """Sample GET endpoint demonstrating API route structure."""
    return {
        "status": "success",
        "echo": "Hello from CareerPilot!",
    }


@app.post("/api/v1/sample", response_model=SampleResponse)
def post_sample(payload: SampleRequest) -> dict[str, Any]:
    """Sample POST endpoint demonstrating request validation."""
    return {
        "status": "success",
        "echo": payload.message,
    }


@app.post("/api/v1/search", response_model=RetrievalResponse)
def search_jobs(payload: SearchRequest) -> RetrievalResponse:
    """Execute hybrid retrieval (dense + sparse fusion) + cross-encoder reranking."""
    try:
        retriever = get_retriever()
        filters = RetrievalFilter(
            location=payload.location,
            locations=payload.locations,
            remote_allowed=payload.remote_allowed,
            experience_level=payload.experience_level,
            work_type=payload.work_type,
            section_type=payload.section_type,
        )
        return retriever.retrieve(
            query=payload.query,
            top_k=payload.top_k,
            prefetch_limit=payload.prefetch_limit,
            min_score=payload.min_score,
            filters=filters,
            max_chunks_per_job=payload.max_chunks_per_job,
        )
    except Exception as e:
        logger.exception("Error executing search for query '%s'", payload.query)
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/query", response_model=UnifiedQueryResponse)
def route_and_execute_query(payload: UnifiedQueryRequest) -> UnifiedQueryResponse:
    """Tri-modal query execution: routes via LLM tool calling, or runs unfiltered offline retrieval."""
    router = get_router()
    synthesizer = get_gemini_synthesizer()
    decision = router.route(
        query=payload.query,
        has_file_attachment=payload.has_file_attachment,
        file_name=payload.file_name,
        synthesizer=synthesizer,
    )

    is_offline = decision.mode == "offline"
    raw_tool_calls = [tc.model_dump() for tc in decision.tool_calls]

    explicit_exp = (
        normalize_qdrant_experience_level(payload.experience_level) or payload.experience_level
        if payload.experience_level is not None
        else None
    )

    explicit_locs = normalize_locations(payload.location, payload.locations)
    effective_plan = decision.plan
    if effective_plan is not None:
        effective_plan = effective_plan.model_copy(
            update={
                "location": payload.location if payload.location is not None else effective_plan.location,
                "locations": explicit_locs if explicit_locs else effective_plan.locations,
                "remote_allowed": (
                    payload.remote_allowed
                    if payload.remote_allowed is not None
                    else effective_plan.remote_allowed
                ),
                "experience_level": (
                    payload.experience_level
                    if payload.experience_level is not None
                    else effective_plan.experience_level
                ),
            }
        )

    # 1. Quantitative / Statistical intent -> Pandas Analytics Tools (+ optional mixed search_jobs)
    if decision.intent == QueryIntent.COUNTING_ANALYTICS:
        engine = get_pandas_engine()
        merged_calls = []
        for tc in decision.tool_calls:
            merged_args = dict(tc.args)
            if explicit_locs:
                merged_args.pop("location", None)
                merged_args["locations"] = explicit_locs
            if payload.remote_allowed is not None:
                merged_args["remote_allowed"] = payload.remote_allowed
            if payload.experience_level is not None:
                merged_args["experience_level"] = explicit_exp
            merged_calls.append(tc.model_copy(update={"args": merged_args}))

        analytics_calls = [tc for tc in merged_calls if tc.name in ANALYTICS_TOOL_NAMES]
        search_calls = [tc for tc in merged_calls if tc.name == "search_jobs"]

        if analytics_calls:
            result = engine.execute_tool_calls(analytics_calls)
            raw_tool_calls = [tc.model_dump() for tc in merged_calls]
        elif effective_plan is not None:
            result = engine.execute_analytics_query(effective_plan)
        else:
            raise HTTPException(
                status_code=500,
                detail="Analytics route produced neither tool calls nor a query plan.",
            )

        if effective_plan is not None:
            result = {**result, "plan": effective_plan.model_dump()}

        summary = result.get("summary", "Statistical calculation completed.")
        citations: list[SourceCitation] = []
        filters_applied = bool(result.get("filters"))

        if search_calls:
            search_args = search_calls[0].args
            s_inferred_locs = normalize_locations(
                search_args.get("location"), search_args.get("locations")
            )
            s_inferred_rem = search_args.get("remote_allowed")
            s_inferred_exp = normalize_qdrant_experience_level(search_args.get("experience_level"))
            s_locs = explicit_locs if explicit_locs else s_inferred_locs
            s_rem = payload.remote_allowed if payload.remote_allowed is not None else s_inferred_rem
            s_exp = explicit_exp if payload.experience_level is not None else s_inferred_exp

            retriever = get_retriever()
            search_filters = RetrievalFilter(
                location=s_locs[0] if len(s_locs) == 1 else None,
                locations=s_locs if len(s_locs) > 1 else None,
                remote_allowed=s_rem,
                experience_level=s_exp,
            )
            retrieval_res = retriever.retrieve(
                query=payload.query,
                top_k=payload.top_k,
                filters=search_filters,
            )
            s_used_inferred = (
                (not explicit_locs and bool(s_inferred_locs))
                or (payload.remote_allowed is None and s_inferred_rem is not None)
                or (payload.experience_level is None and s_inferred_exp is not None)
            )
            s_filters_applied = any(v is not None for v in (s_locs or None, s_rem, s_exp))
            if not retrieval_res.citations and s_used_inferred:
                explicit_only_filters = RetrievalFilter(
                    location=explicit_locs[0] if len(explicit_locs) == 1 else None,
                    locations=explicit_locs if len(explicit_locs) > 1 else None,
                    remote_allowed=payload.remote_allowed,
                    experience_level=explicit_exp,
                )
                retrieval_res = retriever.retrieve(
                    query=payload.query,
                    top_k=payload.top_k,
                    filters=explicit_only_filters,
                )
                s_filters_applied = any(
                    v is not None for v in (explicit_locs or None, payload.remote_allowed, explicit_exp)
                )

            citations = retrieval_res.citations
            filters_applied = filters_applied or s_filters_applied
            search_summary = (
                synthesizer.synthesize_response(
                    query=payload.query,
                    grounded_context=retrieval_res.grounded_context,
                    citations=citations,
                )
                if citations
                else "No matching job postings found for the qualitative part of the query."
            )
            result = {
                **result,
                "mixed_tools": True,
                "search_summary": search_summary,
                "grounded_context": retrieval_res.grounded_context,
                "tool_calls": raw_tool_calls,
            }
            summary = f"{summary}\n\n---\n\n{search_summary}"

        return UnifiedQueryResponse(
            query=payload.query,
            intent=decision.intent,
            confidence=decision.confidence,
            reasoning=decision.reasoning,
            target_engine=decision.target_engine,
            summary=summary,
            citations=citations,
            data=result,
            mode=decision.mode,
            offline_reason=decision.offline_reason,
            filters_applied=filters_applied,
            tool_calls=raw_tool_calls,
        )

    # 2. CV matching intent -> CV Matcher Pipeline
    if decision.intent == QueryIntent.CV_MATCHING:
        inferred_cv_locs = (
            []
            if is_offline
            else (normalize_locations(effective_plan.location, effective_plan.locations) if effective_plan else [])
        )
        resolved_locs = explicit_locs if explicit_locs else inferred_cv_locs
        resolved_loc = resolved_locs[0] if len(resolved_locs) == 1 else None
        resolved_rem = (
            payload.remote_allowed
            if payload.remote_allowed is not None
            else (None if is_offline else (effective_plan.remote_allowed if effective_plan else None))
        )
        resolved_exp = (
            explicit_exp
            if payload.experience_level is not None
            else (None if is_offline else (effective_plan.experience_level if effective_plan else None))
        )

        # Trust validated match_cv.has_resume_text when no document attachment is provided
        match_cv_call = next((tc for tc in decision.tool_calls if tc.name == "match_cv"), None)
        has_resume_text = (
            bool(match_cv_call.args.get("has_resume_text")) if match_cv_call is not None else False
        )
        if not payload.has_file_attachment and not payload.file_name and not has_resume_text:
            return UnifiedQueryResponse(
                query=payload.query,
                intent=decision.intent,
                confidence=decision.confidence,
                reasoning=decision.reasoning,
                target_engine=decision.target_engine,
                summary=(
                    "To match jobs against your background, please paste your resume text "
                    "(including your skills and experience) or upload a PDF, TXT, or MD file "
                    "in the **Resume Gap Analysis** tab."
                ),
                citations=[],
                data={"requires_cv_input": True, "matches": []},
                mode=decision.mode,
                offline_reason=decision.offline_reason,
                filters_applied=any(
                    v is not None for v in (resolved_locs or None, resolved_rem, resolved_exp)
                ),
                tool_calls=raw_tool_calls,
            )

        matcher = get_cv_matcher()
        cv_kwargs: dict[str, Any] = {
            "cv_source": payload.query,
            "top_k": payload.top_k,
            "location": resolved_loc,
            "remote_allowed": resolved_rem,
            "experience_level": resolved_exp,
        }
        if len(resolved_locs) > 1:
            cv_kwargs["locations"] = resolved_locs
        report = matcher.match_cv(**cv_kwargs)

        analyses = report.top_matches
        report_mode = getattr(report, "mode", decision.mode)
        if not analyses:
            summary = "CV received. Please provide technical background or upload a PDF/TXT resume file."
        elif report_mode == "offline":
            summary = (
                f"Offline CV match: retrieved {len(analyses)} similar roles via hybrid search + reranker "
                "(LLM skill-gap analysis unavailable)."
            )
        else:
            summary = f"Evaluated CV against tech postings: identified {len(analyses)} matching roles."
        if isinstance(report, BaseModel):
            cv_data = report.model_dump()
            cv_data["matches"] = [a.model_dump() for a in analyses]
        else:
            cv_data = {"matches": [a.model_dump() if hasattr(a, "model_dump") else a for a in analyses]}
        return UnifiedQueryResponse(
            query=payload.query,
            intent=decision.intent,
            confidence=decision.confidence,
            reasoning=decision.reasoning,
            target_engine=decision.target_engine,
            summary=summary,
            citations=[],
            data=cv_data,
            mode=report_mode,
            offline_reason=getattr(report, "offline_reason", decision.offline_reason),
            filters_applied=any(
                v is not None for v in (resolved_locs or None, resolved_rem, resolved_exp)
            ),
            tool_calls=raw_tool_calls,
        )

    # 3. Qualitative / Semantic intent (and Offline Mode) -> Hybrid Retrieval + Cross-Encoder Reranker
    retriever = get_retriever()
    inferred_locs = (
        []
        if is_offline
        else (normalize_locations(effective_plan.location, effective_plan.locations) if effective_plan else [])
    )
    inferred_remote = None if is_offline else (effective_plan.remote_allowed if effective_plan else None)
    inferred_exp = (
        None
        if is_offline
        else (
            normalize_qdrant_experience_level(effective_plan.experience_level)
            if effective_plan
            else None
        )
    )

    resolved_locs = explicit_locs if explicit_locs else inferred_locs
    resolved_remote = (
        payload.remote_allowed if payload.remote_allowed is not None else inferred_remote
    )
    resolved_exp = explicit_exp if payload.experience_level is not None else inferred_exp

    filters = RetrievalFilter(
        location=resolved_locs[0] if len(resolved_locs) == 1 else None,
        locations=resolved_locs if len(resolved_locs) > 1 else None,
        remote_allowed=resolved_remote,
        experience_level=resolved_exp,
    )
    retrieval_res = retriever.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        filters=filters,
    )

    used_inferred_filter = (not is_offline) and (
        (not explicit_locs and bool(inferred_locs))
        or (payload.remote_allowed is None and inferred_remote is not None)
        or (payload.experience_level is None and inferred_exp is not None)
    )
    filters_applied = any(
        v is not None for v in (resolved_locs or None, resolved_remote, resolved_exp)
    )
    if not retrieval_res.citations and used_inferred_filter:
        # Relax inferred tool-call filters when casual phrasing yields zero Qdrant matches
        explicit_only_filters = RetrievalFilter(
            location=explicit_locs[0] if len(explicit_locs) == 1 else None,
            locations=explicit_locs if len(explicit_locs) > 1 else None,
            remote_allowed=payload.remote_allowed,
            experience_level=explicit_exp,
        )
        retrieval_res = retriever.retrieve(
            query=payload.query,
            top_k=payload.top_k,
            filters=explicit_only_filters,
        )
        filters_applied = any(
            v is not None for v in (explicit_locs or None, payload.remote_allowed, explicit_exp)
        )

    if not retrieval_res.citations:
        summary = "No matching job postings found for the query."
    elif is_offline:
        offline_notice = {
            "offline_env": (
                "⚠️ **Offline Mode Enabled**\n"
                "Running plain hybrid search + reranker (inferred filters, analytics tools, and AI synthesis disabled; "
                "explicit user filters are still applied)."
            ),
            "llm_unavailable": (
                "⚠️ **Gemini Temporarily Unavailable**\n"
                "Falling back to plain hybrid search + reranker (inferred filters and AI synthesis skipped; "
                "explicit user filters are still applied)."
            ),
            "invalid_tool_call": (
                "⚠️ **Tool Routing Fallback**\n"
                "Showing plain hybrid search + reranker results (inferred filters and AI synthesis skipped; "
                "explicit user filters are still applied)."
            ),
            "llm_disabled": (
                "⚠️ **LLM Routing Disabled**\n"
                "Showing plain hybrid search + reranker results (explicit user filters are still applied)."
            ),
        }.get(decision.offline_reason or "")
        summary = synthesizer.extract_offline_summary(
            query=payload.query,
            citations=retrieval_res.citations,
            warning_message=offline_notice,
        )
    else:
        summary = synthesizer.synthesize_response(
            query=payload.query,
            grounded_context=retrieval_res.grounded_context,
            citations=retrieval_res.citations,
        )

    sem_data: dict[str, Any] = {"grounded_context": retrieval_res.grounded_context}
    if effective_plan is not None:
        sem_data["plan"] = effective_plan.model_dump()

    return UnifiedQueryResponse(
        query=payload.query,
        intent=decision.intent,
        confidence=decision.confidence,
        reasoning=decision.reasoning,
        target_engine=decision.target_engine,
        summary=summary,
        citations=retrieval_res.citations,
        data=sem_data,
        mode=decision.mode,
        offline_reason=decision.offline_reason,
        filters_applied=filters_applied,
        tool_calls=raw_tool_calls,
    )


@app.post("/api/v1/cv/match", response_model=CVMatchReport)
def match_cv_endpoint(payload: CVMatchRequest) -> CVMatchReport:
    """Execute CV matching and skills gap analysis from raw text or pasted resume."""
    try:
        matcher = get_cv_matcher()
        cv_kwargs: dict[str, Any] = {
            "cv_source": payload.text,
            "top_k": payload.top_k,
            "remote_only": payload.remote_only,
            "section_filter": payload.section_filter,
        }
        if payload.location is not None:
            cv_kwargs["location"] = payload.location
        if payload.locations is not None:
            cv_kwargs["locations"] = payload.locations
        if payload.experience_level is not None:
            cv_kwargs["experience_level"] = payload.experience_level
        return matcher.match_cv(**cv_kwargs)
    except Exception as e:
        logger.exception("Error executing CV match from text")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/v1/cv/upload", response_model=CVMatchReport)
def upload_and_match_cv_endpoint(
    file: Annotated[UploadFile, File(description="Resume document (PDF, TXT, or MD)")],
    top_k: Annotated[int, Form()] = 5,
    remote_only: Annotated[bool, Form()] = False,
) -> CVMatchReport:
    """Execute CV matching and skills gap analysis from uploaded resume file."""
    try:
        filename = file.filename or "resume.txt"
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file format '{suffix or 'unknown'}'. "
                    "Supported formats are .pdf, .txt, and .md."
                ),
            )

        max_bytes = get_settings().max_cv_upload_mb * 1024 * 1024
        content = file.file.read(max_bytes + 1)
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {get_settings().max_cv_upload_mb} MB.",
            )

        extracted_text = ""
        if suffix == ".pdf":
            try:
                extracted_text = CVParser.extract_text_from_pdf(content)
            except Exception as pdf_err:
                logger.warning("Local PDF extraction failed: %s", pdf_err)
                # Attempt Gemini multimodal vision fallback if key is configured
                synth = get_gemini_synthesizer()
                if synth.is_configured:
                    logger.info("Attempting Gemini multimodal vision extraction for PDF...")
                    extracted_text = synth.transcribe_pdf_multimodal(content)
                if not extracted_text:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"Could not extract text from PDF: {pdf_err}. "
                            "Make sure 'pypdf' is installed in your active environment ('pip install pypdf'), "
                            "configure GEMINI_API_KEY in .env for vision OCR, or switch to the 'Paste Text' tab."
                        ),
                    ) from pdf_err

            if not extracted_text.strip():
                # Attempt Gemini vision fallback if pypdf extracted empty string (e.g. scanned/image PDF)
                synth = get_gemini_synthesizer()
                if synth.is_configured:
                    logger.info("pypdf extracted empty text; attempting Gemini vision OCR...")
                    extracted_text = synth.transcribe_pdf_multimodal(content)

                if not extracted_text.strip():
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "Could not extract text from PDF. The document may be scanned or image-only. "
                            "Please configure GEMINI_API_KEY in .env for multimodal OCR, or paste your resume text in the 'Paste Text' tab."
                        ),
                    )
        else:
            extracted_text = content.decode("utf-8", errors="ignore")

        matcher = get_cv_matcher()
        return matcher.match_cv(
            cv_source=extracted_text,
            filename=filename,
            top_k=top_k,
            remote_only=remote_only,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error processing uploaded CV file")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/v1/eval/summary")
def get_evaluation_summary() -> dict[str, Any]:
    """Return the empirical retrieval architecture ablation summary from eval/results.json."""
    eval_path = Path(__file__).resolve().parent.parent / "eval" / "results.json"
    results: dict[str, Any] = {}
    if eval_path.exists():
        try:
            with eval_path.open("r", encoding="utf-8") as f:
                results = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Could not read evaluation file %s: %s", eval_path, e)

    ablation_table = results.get("ablation_table", [])
    total_queries = results.get("total_queries", 90)

    cv_benchmark = dict(
        results.get(
            "cv_benchmark",
            {
                "evaluated": False,
                "status": "not_evaluated",
                "note": "Phase 2 CV matching evaluation has not been run yet.",
            },
        )
    )

    rerank_system = next(
        (s for s in ablation_table if s.get("system_name") == "hybrid_reranker"),
        None,
    )
    retrieval_benchmark = (
        {
            "total_queries": total_queries,
            "strict_queries_evaluated": rerank_system.get("strict_queries_evaluated"),
            "mean_precision_at_5_lenient": rerank_system["mean_p5_lenient"],
            "mean_precision_at_5_strict": rerank_system["mean_p5_strict"],
            "mean_recall_at_20_lenient": rerank_system["mean_recall_at_20_lenient"],
            "mean_recall_at_20_strict": rerank_system["mean_recall_at_20_strict"],
            "mean_mrr_strict": rerank_system["mean_mrr_strict"],
            "ndcg_at_10": rerank_system["ndcg_at_10"],
        }
        if rerank_system
        else {"total_queries": total_queries}
    )

    return {
        "timestamp": results.get("timestamp", ""),
        "total_queries": total_queries,
        "index_metadata": results.get("index_metadata", {}),
        "runtime_config": results.get("runtime_config", {}),
        "default_retrieval_config": results.get("default_retrieval_config", ""),
        "label_validation": results.get(
            "label_validation",
            "Relevance labels are LLM-judged, not human-validated.",
        ),
        "judge_provenance": results.get("judge_provenance", {}),
        "live_pipeline": results.get("live_pipeline", {}),
        "ablation_table": ablation_table,
        "splits": results.get("splits", {}),
        "paired_tests": results.get("paired_tests", {}),
        "extra_ablations": results.get("extra_ablations", {}),
        "quality_latency_table": results.get("quality_latency_table", []),
        "reranker_uplift": results.get("reranker_uplift", {}),
        "retrieval_benchmark": retrieval_benchmark,
        "cv_benchmark": cv_benchmark,
    }
