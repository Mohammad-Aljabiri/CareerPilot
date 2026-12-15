"""Tri-Modal Query Router and QueryPlan extractor for CareerPilot.

Routes incoming prompts between:
1. COUNTING_ANALYTICS -> Deterministic Pandas DataFrame Engine
2. CV_MATCHING -> Candidate CV Matcher & Skills Gap Analysis
3. SEMANTIC_RETRIEVAL -> Hybrid RAG (Qdrant Dense + Sparse + Reranker)
"""

from __future__ import annotations

import enum
import logging
import os
import re
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

if TYPE_CHECKING:
    from careerpilot.gemini_synthesizer import GeminiSynthesizer

logger = logging.getLogger(__name__)

PlanIntent = Literal["CV_MATCHING", "COUNTING_ANALYTICS", "SEMANTIC_RETRIEVAL"]
AnalyticsOp = Literal[
    "count",
    "top_skills",
    "salary_stats",
    "remote_count",
    "compare_skills",
]


class QueryIntent(str, enum.Enum):
    """Tri-modal routing destinations."""

    COUNTING_ANALYTICS = "counting_analytics"
    CV_MATCHING = "cv_matching"
    SEMANTIC_RETRIEVAL = "semantic_retrieval"


class QueryPlan(BaseModel):
    """Structured query classification and composable filter plan."""

    intent: PlanIntent
    analytics_op: AnalyticsOp | None = None
    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    location: str | None = None
    remote_allowed: bool | None = None
    experience_level: str | None = None

    @field_validator("roles", "skills", mode="before")
    @classmethod
    def _normalize_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("location", "experience_level", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        return stripped or None


class RouterDecision(BaseModel):
    """Routing outcome, classification reasoning, and optional structured query plan."""

    intent: QueryIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    target_engine: str
    extracted_keywords: list[str] = Field(default_factory=list)
    plan: QueryPlan | None = None


_INTENT_MAP: dict[PlanIntent, tuple[QueryIntent, str]] = {
    "CV_MATCHING": (QueryIntent.CV_MATCHING, "CVMatcher"),
    "COUNTING_ANALYTICS": (QueryIntent.COUNTING_ANALYTICS, "PandasAnalyticsEngine"),
    "SEMANTIC_RETRIEVAL": (QueryIntent.SEMANTIC_RETRIEVAL, "HybridRAGRetriever"),
}

_ROLE_MODIFIER_PATTERN = (
    r"(?:ai|artificial\s+intelligence|machine\s+learning|mlops|ml|"
    r"data|backend|back[- ]end|frontend|front[- ]end|full[- ]?stack|"
    r"software|devops|cloud|sre|platform|security|mobile|ios|android|"
    r"qa|test|embedded|systems|network|database|solutions|product|staff|principal)"
)
_ROLE_NOUN_PATTERN = r"(?:engineers?|developers?|scientists?|analysts?|architects?|managers?|interns?|specialists?|roles?)"
_ROLE_PHRASE_RE = re.compile(
    rf"\b({_ROLE_MODIFIER_PATTERN}(?:\s+{_ROLE_MODIFIER_PATTERN})?\s+{_ROLE_NOUN_PATTERN})\b",
    re.IGNORECASE,
)

_EXPERIENCE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:intern|internships?)\b", re.IGNORECASE), "Internship"),
    (re.compile(r"\b(?:entry[- ]level|junior|jr\.?)\b", re.IGNORECASE), "Entry level"),
    (re.compile(r"\bassociate\b", re.IGNORECASE), "Associate"),
    (
        re.compile(r"\b(?:mid[- ]senior(?:\s+level)?|senior|sr\.?|staff|lead)\b", re.IGNORECASE),
        "Mid-Senior level",
    ),
    (re.compile(r"\bdirector\b", re.IGNORECASE), "Director"),
    (re.compile(r"\b(?:executive|vp|vice\s+president|c[- ]level)\b", re.IGNORECASE), "Executive"),
)

_NON_LOCATION_TOKENS = frozenset(
    {
        "the dataset",
        "this dataset",
        "dataset",
        "the database",
        "demand",
        "tech",
        "technology",
        "general",
        "total",
        "all",
        "data roles",
        "tech roles",
        "ai roles",
        "ml roles",
        "backend roles",
        "frontend roles",
        "remote",
        "onsite",
        "on-site",
        "in-person",
        "hybrid",
        "wfh",
        "startups",
        "startup",
        "production",
        "industry",
        "the industry",
        "the market",
        "the field",
        "enterprise",
        "healthcare",
        "finance",
        "fintech",
        "cloud",
        "software",
    }
)

CANONICAL_EXPERIENCE_LEVELS = frozenset(
    {
        "Internship",
        "Entry level",
        "Associate",
        "Mid-Senior level",
        "Director",
        "Executive",
    }
)

_EXPERIENCE_CANONICAL_ALIASES: dict[str, str] = {
    "intern": "Internship",
    "internship": "Internship",
    "internships": "Internship",
    "entry": "Entry level",
    "entry level": "Entry level",
    "entry-level": "Entry level",
    "junior": "Entry level",
    "jr": "Entry level",
    "associate": "Associate",
    "assoc": "Associate",
    "mid-senior": "Mid-Senior level",
    "mid senior": "Mid-Senior level",
    "mid-senior level": "Mid-Senior level",
    "senior": "Mid-Senior level",
    "sr": "Mid-Senior level",
    "staff": "Mid-Senior level",
    "lead": "Mid-Senior level",
    "director": "Director",
    "executive": "Executive",
    "vp": "Executive",
    "c-level": "Executive",
}


def normalize_qdrant_experience_level(value: str | None) -> str | None:
    """Normalize an experience level to an exact Qdrant payload value, or None if unrecognized."""
    if not value or not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    if not cleaned:
        return None
    if cleaned in _EXPERIENCE_CANONICAL_ALIASES:
        return _EXPERIENCE_CANONICAL_ALIASES[cleaned]
    for canonical in CANONICAL_EXPERIENCE_LEVELS:
        if canonical.lower() == cleaned:
            return canonical
    return None


def extract_skills_from_text(text: str) -> list[str]:
    """Find every canonical skill in TECHNICAL_SKILLS_TAXONOMY mentioned in text."""
    from careerpilot.cv_matcher import TECHNICAL_SKILLS_TAXONOMY

    q_lower = text.lower()
    matched: list[str] = []
    for skill, patterns in TECHNICAL_SKILLS_TAXONOMY.items():
        name_lower = skill.lower()
        name_pat = rf"(?<![a-z0-9]){re.escape(name_lower)}(?![a-z0-9])"
        if re.search(name_pat, q_lower):
            matched.append(skill)
            continue
        if skill != "R" and any(re.search(p, q_lower) for p in patterns):
            matched.append(skill)
    return matched


def _normalize_role_phrase(role: str) -> str:
    """Normalize plural suffixes and generic trailing words in an extracted role phrase."""
    cleaned = re.sub(r"\s+", " ", role.strip())
    cleaned = re.sub(r"\bengineers\b", "engineer", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bdevelopers\b", "developer", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bscientists\b", "scientist", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\banalysts\b", "analyst", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\barchitects\b", "architect", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bmanagers\b", "manager", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bspecialists\b", "specialist", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\binterns\b", "intern", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+roles?$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def extract_roles_from_text(text: str) -> list[str]:
    """Extract normalized role phrases from a query."""
    roles: list[str] = []
    seen: set[str] = set()
    for match in _ROLE_PHRASE_RE.finditer(text):
        normalized = _normalize_role_phrase(match.group(1))
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            roles.append(normalized)
    return roles


def extract_location_from_text(text: str, skills: list[str] | None = None) -> str | None:
    """Extract location phrase following 'in <location>' while ignoring non-location nouns."""
    skill_lowers = {s.lower() for s in (skills or [])}
    pattern = re.compile(
        r"\bin\s+([A-Za-z][A-Za-z\s,.-]{1,40}?)(?=\s+(?:roles?|jobs?|positions?|postings?|that|which|with|requiring|mentioning|for|and|or)\b|\?|$)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        candidate = re.sub(r"\b(?:roles?|jobs?|positions?|postings?)\b", "", match.group(1), flags=re.IGNORECASE)
        candidate = candidate.strip(" ,.-")
        cand_lower = candidate.lower()
        if not candidate or cand_lower in _NON_LOCATION_TOKENS or cand_lower in skill_lowers:
            continue
        if re.fullmatch(r"(?:the\s+)?(?:dataset|data|tech|demand)", cand_lower):
            continue
        return candidate.title()
    return None


def extract_remote_flag(text: str) -> bool | None:
    """Detect explicit remote or on-site preference in query text."""
    if re.search(r"\b(?:non[- ]remote|on[- ]?site|in[- ]person)\b", text, re.IGNORECASE):
        return False
    if re.search(r"\b(?:remote|work\s+from\s+home|wfh)\b", text, re.IGNORECASE):
        return True
    return None


def extract_experience_level(text: str) -> str | None:
    """Extract canonical LinkedIn experience level from query text when explicitly mentioned."""
    for pattern, canonical in _EXPERIENCE_PATTERNS:
        if pattern.search(text):
            return canonical
    return None


class TriModalRouter:
    """Classifies user queries and extracts structured QueryPlans for execution."""

    # Quantitative / counting / statistical regex patterns
    COUNTING_PATTERNS: ClassVar[list[str]] = [
        r"\bhow\s+many\b",
        r"\bcount\s+(?:of|the)?\b",
        r"\bnumber\s+of\b",
        r"\baverage\s+salary\b",
        r"\bmedian\s+salary\b",
        r"\bhow\s+much\s+(?:do|does)\b",
        r"\bsalary\s+range\b",
        r"\bwhat\s+(?:is|are)\s+the\s+(?:average|median)\s+salary\b",
        r"\bsalar(?:y|ies)\b",
        r"\bpercentage\s+of\b",
        r"\bproportion\s+of\b",
        r"\btotal\s+(?:number\s+of\s+)?postings\b",
        r"\bdistribution\s+of\b",
        r"\bmost\s+(?:requested|popular|common|in[- ]demand)\b",
        r"\btop\s+\d*\s*(?:tools|skills|technologies|languages)\b",
    ]

    # Qualitative comparison patterns that must stay on SEMANTIC_RETRIEVAL unless quantitative
    QUALITATIVE_COMPARISON_PATTERNS: ClassVar[list[str]] = [
        r"\bdifferences?\s+between\b",
        r"\bhow\s+do\s+.+?\s+differ\b",
        r"\b(?:responsibilities|duties|day[- ]to[- ]day|workflow|career\s+path)\b",
    ]

    QUANTITATIVE_CUE_PATTERN: ClassVar[str] = (
        r"\b(?:how\s+many|count|counts|number\s+of|salar(?:y|ies)|pay|compensation|"
        r"wage|percentage|proportion|postings?|demand|popularity|frequency|"
        r"most\s+(?:requested|popular|common|in[- ]demand)|"
        r"top\s+\d*\s*(?:tools|skills|technologies|languages))\b"
    )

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

    def __init__(
        self,
        synthesizer: GeminiSynthesizer | None = None,
        offline: bool | None = None,
    ) -> None:
        self._synthesizer = synthesizer
        self._offline = offline
        self._counting_compiled = [re.compile(p, re.IGNORECASE) for p in self.COUNTING_PATTERNS]
        self._qualitative_cmp_compiled = [
            re.compile(p, re.IGNORECASE) for p in self.QUALITATIVE_COMPARISON_PATTERNS
        ]
        self._quant_cue_compiled = re.compile(self.QUANTITATIVE_CUE_PATTERN, re.IGNORECASE)
        self._cv_compiled = [re.compile(p, re.IGNORECASE) for p in self.CV_PATTERNS]

    def _is_offline(self) -> bool:
        """Return True if offline mode is explicitly enabled."""
        if self._offline is True:
            return True
        if self._offline is False:
            return False
        for env_name in ("CAREERPILOT_OFFLINE", "OFFLINE_MODE"):
            if os.getenv(env_name, "").strip().lower() in ("1", "true", "yes"):
                return True
        return False

    def _get_synthesizer(
        self,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> GeminiSynthesizer:
        """Resolve the GeminiSynthesizer instance for LLM-assisted planning."""
        if synthesizer is not None:
            return synthesizer
        if self._synthesizer is not None:
            return self._synthesizer
        from careerpilot.gemini_synthesizer import GeminiSynthesizer

        return GeminiSynthesizer()

    @staticmethod
    def _build_planner_prompt(query: str) -> str:
        """Construct a strict JSON-only query planning prompt for Gemini."""
        return (
            "You are the query planner for CareerPilot, a tech job market assistant.\n"
            "Classify the user query and extract structured filters as a SINGLE JSON object "
            "matching this exact schema:\n"
            "{\n"
            '  "intent": "CV_MATCHING" | "COUNTING_ANALYTICS" | "SEMANTIC_RETRIEVAL",\n'
            '  "analytics_op": "count" | "top_skills" | "salary_stats" | "remote_count" | "compare_skills" | null,\n'
            '  "roles": [string],\n'
            '  "skills": [string],\n'
            '  "location": string | null,\n'
            '  "remote_allowed": boolean | null,\n'
            '  "experience_level": "Internship" | "Entry level" | "Associate" | "Mid-Senior level" | "Director" | "Executive" | null\n'
            "}\n\n"
            "Routing rules:\n"
            '- Use "CV_MATCHING" only when the user submits a CV/resume or asks to match their own profile/skills.\n'
            '- Use "COUNTING_ANALYTICS" only for quantitative questions over the job dataset: counts, percentages, '
            'top/most requested skills ("top_skills"), salary statistics ("salary_stats"), remote counts ("remote_count"), '
            'or quantitative skill count comparisons ("compare_skills", e.g., "Python vs TypeScript postings").\n'
            '- Use "SEMANTIC_RETRIEVAL" for qualitative questions, job descriptions, requirements, interview advice, '
            'and qualitative role comparisons (e.g., "Compare responsibilities of ML engineer vs data scientist", '
            '"What is the difference between X and Y roles?"). Set analytics_op to null.\n'
            "- Extract all applicable filters (roles, technical skills, location, remote_allowed, experience_level). "
            "Use [] for empty lists and null for unset optional fields.\n"
            "- Output JSON ONLY with no markdown fences or commentary.\n\n"
            f'User query: "{query}"'
        )

    def plan_with_llm(
        self,
        query: str,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> QueryPlan | None:
        """Optionally classify and extract a QueryPlan via Gemini JSON output."""
        if self._is_offline():
            return None

        synth = self._get_synthesizer(synthesizer)
        if not synth.is_configured:
            return None

        raw_json = synth.generate_json(self._build_planner_prompt(query))
        if not isinstance(raw_json, str) or not raw_json.strip():
            return None

        try:
            plan = QueryPlan.model_validate_json(raw_json)
            logger.info("LLM query planner produced intent=%s op=%s", plan.intent, plan.analytics_op)
            return plan
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("Invalid QueryPlan JSON from Gemini (%s); falling back to regex.", exc)
            return None

    def _infer_analytics_op(
        self,
        query_strip: str,
        skills: list[str],
        roles: list[str],
        location: str | None,
        remote_allowed: bool | None,
    ) -> AnalyticsOp:
        """Determine the deterministic Pandas analytics operation for a quantitative query."""
        q_lower = query_strip.lower()
        if re.search(
            r"\b(?:most\s+(?:requested|popular|common|in[- ]demand)|top\s+\d*\s*(?:tools|skills|technologies|languages))\b",
            q_lower,
        ):
            return "top_skills"
        if any(w in q_lower for w in ("salary", "salaries", "pay", "compensation", "earn", "wage")):
            return "salary_stats"
        if len(skills) >= 2 and re.search(r"\b(?:vs\.?|versus|compare|comparison)\b", q_lower):
            return "compare_skills"
        if (
            remote_allowed is True
            and not skills
            and not roles
            and not location
            and "remote" in q_lower
        ):
            return "remote_count"
        return "count"

    def _matches_counting_fallback(
        self,
        query_strip: str,
        skills: list[str],
    ) -> tuple[bool, str | None]:
        """Decide whether regex fallback classifies query as COUNTING_ANALYTICS."""
        has_quant_cue = bool(self._quant_cue_compiled.search(query_strip))

        # Qualitative comparisons ("Compare responsibilities...", "difference between...") -> SEMANTIC_RETRIEVAL
        if not has_quant_cue:
            for pattern in self._qualitative_cmp_compiled:
                if pattern.search(query_strip):
                    return False, None

        for pattern in self._counting_compiled:
            if pattern.search(query_strip):
                return True, pattern.pattern

        # Allow pure skill comparison ("Compare Python vs TypeScript") when >=2 skills and no qualitative cues
        if (
            re.search(r"\b(?:vs\.?|versus|compare|comparison)\b", query_strip, re.IGNORECASE)
            and len(skills) >= 2
            and not any(p.search(query_strip) for p in self._qualitative_cmp_compiled)
        ):
            return True, r"\b(?:vs\.?|versus|compare|comparison)\b"

        return False, None

    def plan_deterministic(
        self,
        query: str,
        has_file_attachment: bool = False,
        file_name: str | None = None,
    ) -> tuple[QueryPlan, str, float]:
        """Deterministically classify query and extract a structured QueryPlan via regex/heuristics."""
        query_strip = query.strip()
        fname = (file_name or "").lower()

        if has_file_attachment or fname.endswith((".pdf", ".txt", ".md")):
            return (
                QueryPlan(intent="CV_MATCHING"),
                "Document file attachment detected (CV/Resume upload).",
                1.0,
            )

        for pattern in self._cv_compiled:
            if pattern.search(query_strip):
                return (
                    QueryPlan(intent="CV_MATCHING"),
                    f"Query matches candidate CV submission pattern: '{pattern.pattern}'.",
                    0.95,
                )

        skills = extract_skills_from_text(query_strip)
        roles = extract_roles_from_text(query_strip)
        location = extract_location_from_text(query_strip, skills=skills)
        remote_allowed = extract_remote_flag(query_strip)
        experience_level = extract_experience_level(query_strip)

        is_counting, matched_pattern = self._matches_counting_fallback(query_strip, skills)
        if is_counting:
            op = self._infer_analytics_op(query_strip, skills, roles, location, remote_allowed)
            plan = QueryPlan(
                intent="COUNTING_ANALYTICS",
                analytics_op=op,
                roles=roles,
                skills=skills,
                location=location,
                remote_allowed=remote_allowed,
                experience_level=experience_level,
            )
            reasoning = (
                f"Query requires deterministic counting/aggregation ('{matched_pattern}') "
                "- routing to pandas to avoid RAG hallucination."
            )
            return plan, reasoning, 0.95

        plan = QueryPlan(
            intent="SEMANTIC_RETRIEVAL",
            analytics_op=None,
            roles=roles,
            skills=skills,
            location=location,
            remote_allowed=remote_allowed,
            experience_level=experience_level,
        )
        return (
            plan,
            "Qualitative or domain question regarding job responsibilities, skills, or tech roles.",
            0.90,
        )

    def plan_query(
        self,
        query: str,
        has_file_attachment: bool = False,
        file_name: str | None = None,
        synthesizer: GeminiSynthesizer | None = None,
        use_llm: bool = True,
    ) -> QueryPlan:
        """Build a QueryPlan using Gemini if available, automatically falling back to regex."""
        query_strip = query.strip()
        fname = (file_name or "").lower()

        # Deterministic fast path for attachments and explicit CV submission prompts
        if has_file_attachment or fname.endswith((".pdf", ".txt", ".md")):
            return QueryPlan(intent="CV_MATCHING")
        for pattern in self._cv_compiled:
            if pattern.search(query_strip):
                return QueryPlan(intent="CV_MATCHING")

        if use_llm:
            llm_plan = self.plan_with_llm(query_strip, synthesizer=synthesizer)
            if llm_plan is not None:
                return llm_plan

        det_plan, _, _ = self.plan_deterministic(
            query_strip,
            has_file_attachment=has_file_attachment,
            file_name=file_name,
        )
        return det_plan

    def route(
        self,
        query: str,
        has_file_attachment: bool = False,
        file_name: str | None = None,
        synthesizer: GeminiSynthesizer | None = None,
        use_llm: bool = True,
    ) -> RouterDecision:
        """Route query to the appropriate engine, attaching the extracted QueryPlan."""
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
                plan=QueryPlan(intent="CV_MATCHING"),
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
                    plan=QueryPlan(intent="CV_MATCHING"),
                )

        # Rule 3: Optional LLM-assisted planning with automatic deterministic fallback
        if use_llm:
            llm_plan = self.plan_with_llm(query_strip, synthesizer=synthesizer)
            if llm_plan is not None:
                intent_enum, target_engine = _INTENT_MAP[llm_plan.intent]
                keywords = list(
                    dict.fromkeys(
                        [
                            *llm_plan.skills,
                            *llm_plan.roles,
                            *([llm_plan.location] if llm_plan.location else []),
                        ]
                    )
                )
                return RouterDecision(
                    intent=intent_enum,
                    confidence=0.96,
                    reasoning=f"LLM query planner classified intent={llm_plan.intent} (op={llm_plan.analytics_op}).",
                    target_engine=target_engine,
                    extracted_keywords=keywords,
                    plan=llm_plan,
                )

        # Rule 4: Deterministic regex / heuristic fallback
        det_plan, reasoning, confidence = self.plan_deterministic(
            query_strip,
            has_file_attachment=has_file_attachment,
            file_name=file_name,
        )
        intent_enum, target_engine = _INTENT_MAP[det_plan.intent]
        keywords = list(
            dict.fromkeys(
                [
                    *det_plan.skills,
                    *det_plan.roles,
                    *([det_plan.location] if det_plan.location else []),
                ]
            )
        )
        logger.info("Routed to %s via deterministic fallback", det_plan.intent)
        return RouterDecision(
            intent=intent_enum,
            confidence=confidence,
            reasoning=reasoning,
            target_engine=target_engine,
            extracted_keywords=keywords,
            plan=det_plan,
        )
