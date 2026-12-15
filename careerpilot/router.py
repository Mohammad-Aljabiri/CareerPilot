"""Tri-Modal Query Router for CareerPilot.

Routes incoming prompts between:
1. COUNTING_ANALYTICS -> Deterministic Pandas DataFrame Engine
2. CV_MATCHING -> Candidate CV Matcher & Skills Gap Analysis
3. SEMANTIC_RETRIEVAL -> Hybrid RAG (Qdrant Dense + Sparse + Reranker)
"""

from __future__ import annotations

import enum
import logging
import re
from typing import ClassVar

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class QueryIntent(str, enum.Enum):
    """Tri-modal routing destinations."""

    COUNTING_ANALYTICS = "counting_analytics"
    CV_MATCHING = "cv_matching"
    SEMANTIC_RETRIEVAL = "semantic_retrieval"


class RouterDecision(BaseModel):
    """Routing outcome and classification reasoning."""

    intent: QueryIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    target_engine: str
    extracted_keywords: list[str] = Field(default_factory=list)


class TriModalRouter:
    """Classifies user queries to prevent RAG hallucination on statistical questions and properly trigger CV flows."""

    # Regex patterns indicating quantitative / counting / statistical questions
    COUNTING_PATTERNS: ClassVar[list[str]] = [
        r"\bhow\s+many\b",
        r"\bcount\s+(?:of|the)?\b",
        r"\bnumber\s+of\b",
        r"\baverage\s+salary\b",
        r"\bmedian\s+salary\b",
        r"\bhow\s+much\s+(?:do|does)\b",
        r"\bsalary\s+range\b",
        r"\bwhat\s+(?:is|are)\s+the\s+(?:average|median)\s+salary\b",
        r"\bpercentage\s+of\b",
        r"\bproportion\s+of\b",
        r"\btotal\s+(?:number\s+of\s+)?postings\b",
        r"\bdistribution\s+of\b",
        r"\bmost\s+(?:requested|popular|common|in[- ]demand)\b",
        r"\btop\s+\d*\s*(?:tools|skills|technologies|languages)\b",
        r"\b(?:compare|comparison)\b",
        r"\bvs\.?\b",
    ]

    # Regex patterns indicating candidate CV submission or profile matching
    CV_PATTERNS: ClassVar[list[str]] = [
        r"\bmy\s+(?:cv|resume)\b",
        r"\bhere\s+is\s+my\s+(?:cv|resume)\b",
        r"\bmatch\s+(?:my\s+)?(?:skills|profile|experience)\b",
        r"\bwhat\s+jobs\s+(?:suit|fit)\s+me\b",
        r"\breview\s+my\s+(?:resume|cv)\b",
        r"\bevaluate\s+my\s+(?:resume|cv|profile)\b",
        r"\bfind\s+(?:me\s+)?jobs\s+for\s+my\s+(?:skills|resume|experience)\b",
        r"\bi\s+have\s+\d+\+?\s+years\s+of\s+experience\b",
        r"^resume:\s*",
        r"^cv:\s*",
    ]

    def __init__(self) -> None:
        self._counting_compiled = [re.compile(p, re.IGNORECASE) for p in self.COUNTING_PATTERNS]
        self._cv_compiled = [re.compile(p, re.IGNORECASE) for p in self.CV_PATTERNS]

    def route(
        self,
        query: str,
        has_file_attachment: bool = False,
        file_name: str | None = None,
    ) -> RouterDecision:
        """Deterministically route query to the appropriate engine."""
        query_strip = query.strip()
        fname = (file_name or "").lower()

        # Rule 1: Direct document attachment (PDF, TXT, MD) -> CV_MATCHING
        if has_file_attachment or fname.endswith((".pdf", ".txt", ".md")):
            logger.info("Routed to CV_MATCHING due to document attachment ('%s')", file_name)
            return RouterDecision(
                intent=QueryIntent.CV_MATCHING,
                confidence=1.0,
                reasoning="Document file attachment detected (CV/Resume upload).",
                target_engine="CVMatcher",
                extracted_keywords=[file_name] if file_name else [],
            )

        # Rule 2: Explicit CV / resume text pattern match
        for pattern in self._cv_compiled:
            if pattern.search(query_strip):
                logger.info("Routed to CV_MATCHING via pattern '%s'", pattern.pattern)
                return RouterDecision(
                    intent=QueryIntent.CV_MATCHING,
                    confidence=0.95,
                    reasoning=f"Query matches candidate CV submission pattern: '{pattern.pattern}'.",
                    target_engine="CVMatcher",
                )

        # Rule 3: Quantitative / Counting / Statistical pattern match
        for pattern in self._counting_compiled:
            if pattern.search(query_strip):
                logger.info("Routed to COUNTING_ANALYTICS via pattern '%s'", pattern.pattern)
                return RouterDecision(
                    intent=QueryIntent.COUNTING_ANALYTICS,
                    confidence=0.95,
                    reasoning=f"Query requires deterministic counting/aggregation ('{pattern.pattern}') - routing to pandas to avoid RAG hallucination.",
                    target_engine="PandasAnalyticsEngine",
                )

        # Rule 4: Qualitative / Semantic Job Q&A fallback
        logger.info("Routed to SEMANTIC_RETRIEVAL for qualitative job search")
        return RouterDecision(
            intent=QueryIntent.SEMANTIC_RETRIEVAL,
            confidence=0.90,
            reasoning="Qualitative or domain question regarding job responsibilities, skills, or tech roles.",
            target_engine="HybridRAGRetriever",
        )
