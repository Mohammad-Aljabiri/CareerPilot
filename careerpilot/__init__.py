"""CareerPilot package initialization and public exports."""

from careerpilot.chunker import (
    build_context_header,
    chunk_job,
    extract_sections,
    normalize_job_text,
    split_long_text,
)
from careerpilot.cv_matcher import CVMatcher, SkillGapAnalysis
from careerpilot.cv_parser import CandidateProfile, CVParser
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.evaluator import CareerPilotEvaluator
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.reranker import BGEReranker, build_candidate_passage
from careerpilot.retriever import (
    CareerPilotRetriever,
    RetrievalFilter,
    RetrievalResponse,
    SourceCitation,
    build_qdrant_filter,
    format_grounded_context,
)
from careerpilot.router import QueryIntent, RouterDecision, TriModalRouter
from careerpilot.vector_store import CareerPilotVectorStore

__version__ = "0.1.0"

__all__ = [
    "normalize_job_text",
    "extract_sections",
    "split_long_text",
    "chunk_job",
    "build_context_header",
    "BGEM3Embedder",
    "BGEReranker",
    "build_candidate_passage",
    "CareerPilotRetriever",
    "RetrievalFilter",
    "RetrievalResponse",
    "SourceCitation",
    "build_qdrant_filter",
    "format_grounded_context",
    "CareerPilotVectorStore",
    "CVParser",
    "CandidateProfile",
    "CVMatcher",
    "CareerPilotEvaluator",
    "SkillGapAnalysis",
    "PandasAnalyticsEngine",
    "TriModalRouter",
    "QueryIntent",
    "RouterDecision",
]
