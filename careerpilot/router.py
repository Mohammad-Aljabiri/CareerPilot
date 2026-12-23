"""Tri-Modal Query Router using Gemini native tool calling for CareerPilot.

Routes incoming prompts between:
1. COUNTING_ANALYTICS -> Deterministic Pandas DataFrame tools (count_jobs, salary_stats, top_skills, compare_skills)
2. CV_MATCHING -> Candidate CV Matcher & Skills Gap Analysis (match_cv)
3. SEMANTIC_RETRIEVAL -> Hybrid RAG (search_jobs via Qdrant Dense + Sparse + Reranker)

In offline mode (no API key, CAREERPILOT_OFFLINE=1, or LLM/validation failure),
skips inferred filters and regex heuristics and routes directly to unfiltered
SEMANTIC_RETRIEVAL (explicit request filters are still applied by the API layer).
"""

from __future__ import annotations

import enum
import logging
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from careerpilot.config import get_settings, resolve_runtime_mode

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
ExperienceLevelEnum = Literal[
    "Internship",
    "Entry level",
    "Associate",
    "Mid-Senior level",
    "Director",
    "Executive",
]
ToolName = Literal[
    "count_jobs",
    "salary_stats",
    "top_skills",
    "compare_skills",
    "search_jobs",
    "match_cv",
]
RuntimeMode = Literal["online", "offline"]

ANALYTICS_TOOL_NAMES: frozenset[str] = frozenset(
    {"count_jobs", "salary_stats", "top_skills", "compare_skills"}
)


class QueryIntent(str, enum.Enum):
    """Tri-modal routing destinations."""

    COUNTING_ANALYTICS = "counting_analytics"
    CV_MATCHING = "cv_matching"
    SEMANTIC_RETRIEVAL = "semantic_retrieval"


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
    cleaned = " ".join(value.strip().lower().split())
    if not cleaned:
        return None
    if cleaned in _EXPERIENCE_CANONICAL_ALIASES:
        return _EXPERIENCE_CANONICAL_ALIASES[cleaned]
    for canonical in CANONICAL_EXPERIENCE_LEVELS:
        if canonical.lower() == cleaned:
            return canonical
    return None


def _normalize_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        return value
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    return stripped or None


def _normalize_optional_exp(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return None
    normalized = normalize_qdrant_experience_level(stripped)
    return normalized if normalized is not None else stripped


class _BaseFilterArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: str | None = None
    locations: list[str] = Field(default_factory=list)
    remote_allowed: bool | None = None
    experience_level: ExperienceLevelEnum | None = None

    @field_validator("location", mode="before")
    @classmethod
    def _clean_location(cls, value: Any) -> str | None:
        return _normalize_optional_str(value)

    @field_validator("locations", mode="before")
    @classmethod
    def _clean_locations(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)

    @field_validator("experience_level", mode="before")
    @classmethod
    def _clean_experience_level(cls, value: Any) -> str | None:
        return _normalize_optional_exp(value)


class CountJobsArgs(_BaseFilterArgs):
    """Arguments for counting jobs matching composable filters."""

    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)

    @field_validator("roles", "skills", mode="before")
    @classmethod
    def _clean_lists(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)


class SalaryStatsArgs(_BaseFilterArgs):
    """Arguments for annualized USD salary statistics."""

    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)

    @field_validator("roles", "skills", mode="before")
    @classmethod
    def _clean_lists(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)


class TopSkillsArgs(_BaseFilterArgs):
    """Arguments for ranking the most frequently requested skills."""

    roles: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=1, le=25)

    @field_validator("roles", mode="before")
    @classmethod
    def _clean_roles(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)


class CompareSkillsArgs(_BaseFilterArgs):
    """Arguments for side-by-side skill demand comparison across postings."""

    skills: list[str] = Field(..., min_length=2)
    roles: list[str] = Field(default_factory=list)

    @field_validator("roles", "skills", mode="before")
    @classmethod
    def _clean_lists(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)


class SearchJobsArgs(_BaseFilterArgs):
    """Arguments for semantic hybrid retrieval with optional metadata filters."""


class MatchCVArgs(_BaseFilterArgs):
    """Arguments for matching pasted CV/resume text against job postings."""

    has_resume_text: bool = Field(
        ...,
        description=(
            "True ONLY when the user's message contains actual resume/CV content "
            "(skills, experience, projects, or education). False when the user asks "
            "to match their profile/skills without pasting resume text."
        ),
    )


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "count_jobs": CountJobsArgs,
    "salary_stats": SalaryStatsArgs,
    "top_skills": TopSkillsArgs,
    "compare_skills": CompareSkillsArgs,
    "search_jobs": SearchJobsArgs,
    "match_cv": MatchCVArgs,
}

_EXPERIENCE_SCHEMA: dict[str, Any] = {
    "type": "STRING",
    "enum": [
        "Internship",
        "Entry level",
        "Associate",
        "Mid-Senior level",
        "Director",
        "Executive",
    ],
    "description": "LinkedIn canonical experience level if explicitly requested.",
}

_COMMON_FILTER_PROPERTIES: dict[str, Any] = {
    "locations": {
        "type": "ARRAY",
        "items": {"type": "STRING"},
        "description": (
            "One or more cities, states, or regions to match ANY of "
            "(e.g. ['Austin', 'New York'] for 'Austin or New York'). Omit if not requested."
        ),
    },
    "remote_allowed": {
        "type": "BOOLEAN",
        "description": "True for remote/WFH only, False for on-site/non-remote only.",
    },
    "experience_level": _EXPERIENCE_SCHEMA,
}

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "count_jobs",
        "description": (
            "Count exact job postings matching optional roles, technical skills, location, "
            "remote status, or experience level. Use ONLY when the user asks for a number, count, "
            "total, percentage, or share (e.g. 'how many', 'count', 'percentage of postings'). "
            "For 'percentage/share of postings that are remote', set remote_allowed=true. "
            "Do NOT use for open browsing queries without counting words."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "roles": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": (
                        "Job title/role names ONLY (singular, e.g. 'data scientist', 'backend engineer'). "
                        "NEVER put programming languages, frameworks, or tools (e.g. 'Python', 'Docker') in roles."
                    ),
                },
                "skills": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": (
                        "Technical skills, programming languages, frameworks, or tools "
                        "(e.g. 'Python', 'Docker', 'PostgreSQL', 'AWS'). Put 'Python' in skills even for 'Python jobs'."
                    ),
                },
                **_COMMON_FILTER_PROPERTIES,
            },
        },
    },
    {
        "name": "salary_stats",
        "description": (
            "Compute annualized USD salary statistics (median, mean, min, max, sample size) "
            "for jobs matching optional roles, skills, location, remote status, or experience level."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "roles": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": (
                        "Job title/role names ONLY. NEVER put programming languages or tools "
                        "(e.g. 'Python', 'Docker') in roles."
                    ),
                },
                "skills": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": (
                        "Technical skills, programming languages, frameworks, or tools "
                        "(e.g. 'Python', 'PyTorch', 'Kubernetes'). Put 'Python' in skills even for 'Python jobs'."
                    ),
                },
                **_COMMON_FILTER_PROPERTIES,
            },
        },
    },
    {
        "name": "top_skills",
        "description": (
            "Rank the most frequently requested technical skills and tools across job postings "
            "matching optional role, location, remote status, or experience filters."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "roles": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": (
                        "Optional job role filter. For generic 'data roles', pass ['data']."
                    ),
                },
                "limit": {"type": "INTEGER", "description": "Number of top skills to return (1-25, default 10)."},
                **_COMMON_FILTER_PROPERTIES,
            },
        },
    },
    {
        "name": "compare_skills",
        "description": (
            "Compare demand counts side-by-side for 2 or more technical skills (e.g. 'Python vs TypeScript'). "
            "Do NOT use for qualitative comparisons between job roles or responsibilities."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "skills": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Two or more technical skills to compare."},
                "roles": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Optional job role filter."},
                **_COMMON_FILTER_PROPERTIES,
            },
            "required": ["skills"],
        },
    },
    {
        "name": "search_jobs",
        "description": (
            "Run semantic hybrid retrieval over job descriptions for browsing/discovery queries "
            "without counting words (e.g. 'Remote AI roles for entry level'), qualitative questions "
            "(responsibilities, qualifications, typical requirements, interview prep), or qualitative "
            "comparisons between roles (e.g. 'ML engineer vs data scientist responsibilities')."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {**_COMMON_FILTER_PROPERTIES},
        },
    },
    {
        "name": "match_cv",
        "description": (
            "Match a candidate's pasted resume, CV, or personal skills/experience profile against "
            "open job postings and compute skill gaps. Set has_resume_text=true ONLY if the message "
            "itself includes actual resume/CV content; set has_resume_text=false if the user only asks "
            "to match their skills/resume without providing it (even for long requests)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "has_resume_text": {
                    "type": "BOOLEAN",
                    "description": (
                        "True ONLY if the message contains actual resume/CV content "
                        "(skills, work history, projects, or education). False otherwise."
                    ),
                },
                **_COMMON_FILTER_PROPERTIES,
            },
            "required": ["has_resume_text"],
        },
    },
]

_TOOL_TO_ANALYTICS_OP: dict[str, AnalyticsOp] = {
    "count_jobs": "count",
    "salary_stats": "salary_stats",
    "top_skills": "top_skills",
    "compare_skills": "compare_skills",
}


class ToolCallSpec(BaseModel):
    """Validated LLM tool invocation."""

    name: ToolName
    args: dict[str, Any] = Field(default_factory=dict)


class QueryPlan(BaseModel):
    """Structured query classification and composable filter plan."""

    intent: PlanIntent
    analytics_op: AnalyticsOp | None = None
    roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    location: str | None = None
    locations: list[str] = Field(default_factory=list)
    remote_allowed: bool | None = None
    experience_level: str | None = None

    @field_validator("roles", "skills", "locations", mode="before")
    @classmethod
    def _clean_lists(cls, value: Any) -> list[str]:
        return _normalize_str_list(value)

    @field_validator("location", "experience_level", mode="before")
    @classmethod
    def _clean_optional_strs(cls, value: Any) -> str | None:
        return _normalize_optional_str(value)


class RouterDecision(BaseModel):
    """Routing outcome, runtime mode, validated tool calls, and optional QueryPlan."""

    intent: QueryIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    target_engine: str
    extracted_keywords: list[str] = Field(default_factory=list)
    plan: QueryPlan | None = None
    mode: RuntimeMode = "online"
    offline_reason: str | None = None
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)


def tool_call_to_query_plan(tool_call: ToolCallSpec) -> QueryPlan:
    """Convert a validated ToolCallSpec into a backwards-compatible QueryPlan."""
    args = tool_call.args
    roles = list(args.get("roles") or [])
    skills = list(args.get("skills") or [])
    raw_locs: list[str] = []
    if args.get("location"):
        raw_locs.append(str(args["location"]).strip())
    if args.get("locations"):
        raw_locs.extend(str(item).strip() for item in args["locations"] if str(item).strip())
    deduped_locs = list(dict.fromkeys(loc for loc in raw_locs if loc))
    location = deduped_locs[0] if len(deduped_locs) == 1 else None
    remote_allowed = args.get("remote_allowed")
    experience_level = args.get("experience_level")

    if tool_call.name == "match_cv":
        return QueryPlan(
            intent="CV_MATCHING",
            location=location,
            locations=deduped_locs,
            remote_allowed=remote_allowed,
            experience_level=experience_level,
        )
    if tool_call.name == "search_jobs":
        return QueryPlan(
            intent="SEMANTIC_RETRIEVAL",
            location=location,
            locations=deduped_locs,
            remote_allowed=remote_allowed,
            experience_level=experience_level,
        )

    op = _TOOL_TO_ANALYTICS_OP[tool_call.name]
    if (
        tool_call.name == "count_jobs"
        and remote_allowed is True
        and not roles
        and not skills
        and not deduped_locs
        and not experience_level
    ):
        op = "remote_count"

    return QueryPlan(
        intent="COUNTING_ANALYTICS",
        analytics_op=op,
        roles=roles,
        skills=skills,
        location=location,
        locations=deduped_locs,
        remote_allowed=remote_allowed,
        experience_level=experience_level,
    )


def _extract_keywords_from_calls(tool_calls: list[ToolCallSpec]) -> list[str]:
    keywords: list[str] = []
    for tc in tool_calls:
        keywords.extend(tc.args.get("skills") or [])
        keywords.extend(tc.args.get("roles") or [])
        loc = tc.args.get("location")
        if loc:
            keywords.append(str(loc))
        keywords.extend(str(item) for item in (tc.args.get("locations") or []) if item)
    return list(dict.fromkeys(keywords))


def validate_tool_calls(raw_calls: list[dict[str, Any]]) -> list[ToolCallSpec] | None:
    """Validate raw Gemini functionCall dicts against Pydantic tool schemas."""
    if not raw_calls:
        return None
    validated: list[ToolCallSpec] = []
    for call in raw_calls:
        if not isinstance(call, dict):
            return None
        name = call.get("name")
        if not isinstance(name, str) or name not in TOOL_ARG_MODELS:
            logger.warning("Unknown tool name returned by LLM: %r", name)
            return None
        raw_args = call.get("args") or {}
        if not isinstance(raw_args, dict):
            logger.warning("Non-dict args returned for tool '%s': %r", name, raw_args)
            return None
        try:
            parsed = TOOL_ARG_MODELS[name].model_validate(raw_args)
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("Invalid args for tool '%s' (%s); falling back to offline mode.", name, exc)
            return None
        validated.append(ToolCallSpec(name=name, args=parsed.model_dump(exclude_none=True)))
    return validated


class TriModalRouter:
    """Classifies user queries using Gemini native tool calling with unfiltered offline fallback."""

    def __init__(
        self,
        synthesizer: GeminiSynthesizer | None = None,
        offline: bool | None = None,
    ) -> None:
        self._synthesizer = synthesizer
        self._offline = offline

    def _get_synthesizer(
        self,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> GeminiSynthesizer:
        if synthesizer is not None:
            return synthesizer
        if self._synthesizer is not None:
            return self._synthesizer
        from careerpilot.gemini_synthesizer import GeminiSynthesizer

        return GeminiSynthesizer()

    @staticmethod
    def _build_tool_prompt(query: str) -> str:
        """Construct the routing prompt instructing Gemini to pick the right tool(s)."""
        return (
            "You are the query router for CareerPilot, a tech job market intelligence assistant.\n"
            "Select the appropriate tool call(s) to answer the user's request.\n\n"
            "Tool selection rules:\n"
            "- Call `match_cv` ONLY when the user pastes a resume/CV or asks to match their own skills/profile. "
            "Set `has_resume_text: true` ONLY when the message actually contains resume/CV details (skills, "
            "experience, projects, or education); set `has_resume_text: false` when they only request matching "
            "without providing resume text (even if the request is long).\n"
            "- Call `count_jobs` ONLY when the user explicitly asks for a number, count, total, or percentage "
            "(e.g. 'how many', 'count', 'percentage of postings', 'what share'). "
            "If asked what percentage/share of postings are remote, MUST pass `remote_allowed: true`.\n"
            "- Call `salary_stats` for average/median/range salary or compensation questions.\n"
            "- Call `top_skills` for 'most requested/popular/common tools or skills' questions. "
            "For generic 'data roles', pass `roles: ['data']`.\n"
            "- Call `compare_skills` ONLY for quantitative skill demand comparisons (e.g. 'Python vs TypeScript').\n"
            "- Call `search_jobs` for role discovery/browsing queries without counting words "
            "(e.g. 'Remote AI roles for entry level'), qualitative questions (responsibilities, requirements, "
            "day-to-day work), or qualitative comparisons between roles (e.g. 'Compare ML engineer vs data scientist responsibilities').\n"
            "- Programming languages, frameworks, cloud platforms, and tools (e.g. 'Python', 'Docker', 'AWS') "
            "ALWAYS go in `skills`, NEVER in `roles` — even in phrases like 'Python jobs' or 'remote Python jobs'.\n"
            "- For compound requests requiring multiple analytics aggregations OR BOTH statistics and job descriptions "
            "(e.g. 'How many remote Python jobs are there and what do they ask for?'), emit ALL needed tool calls together.\n"
            "- Only populate filters explicitly implied or stated by the user. "
            "Use canonical LinkedIn experience levels when applicable.\n\n"
            f'User query: "{query}"'
        )

    @staticmethod
    def _offline_decision(reason: str) -> RouterDecision:
        return RouterDecision(
            intent=QueryIntent.SEMANTIC_RETRIEVAL,
            confidence=1.0,
            reasoning=(
                f"Offline mode ({reason}): skipping inferred filters and regex heuristics; "
                "running plain hybrid search + reranker on the raw query."
            ),
            target_engine="HybridRAGRetriever",
            plan=None,
            mode="offline",
            offline_reason=reason,
            tool_calls=[],
        )

    def route(
        self,
        query: str,
        has_file_attachment: bool = False,
        file_name: str | None = None,
        synthesizer: GeminiSynthesizer | None = None,
        use_llm: bool = True,
    ) -> RouterDecision:
        """Route a query via Gemini tool calling, or fall back to unfiltered offline retrieval."""
        query_strip = query.strip()
        fname = (file_name or "").lower()
        synth = self._get_synthesizer(synthesizer)
        runtime_mode, offline_reason = resolve_runtime_mode(
            offline_override=self._offline,
            llm_configured=synth.is_configured,
        )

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
                mode=runtime_mode,
                offline_reason=offline_reason,
                tool_calls=[ToolCallSpec(name="match_cv", args={"has_resume_text": True})],
            )

        # Rule 2: Offline mode / LLM disabled -> skip inferred filters & run raw hybrid+reranker
        if not use_llm:
            return self._offline_decision("llm_disabled")
        if runtime_mode == "offline":
            return self._offline_decision(offline_reason or "offline_env")

        # Rule 3: Native Gemini tool calling
        response = synth.call_with_tools(
            prompt=self._build_tool_prompt(query_strip),
            tool_declarations=TOOL_DECLARATIONS,
            timeout=get_settings().llm_tool_timeout_s,
        )
        if not response or not response.get("function_calls"):
            logger.warning("Gemini tool calling returned no calls; falling back to offline retrieval.")
            return self._offline_decision("llm_unavailable")

        validated = validate_tool_calls(response["function_calls"])
        if not validated:
            return self._offline_decision("invalid_tool_call")

        # Prioritize match_cv, then analytics tools (preserving all of them), then search_jobs
        cv_calls = [tc for tc in validated if tc.name == "match_cv"]
        analytics_calls = [tc for tc in validated if tc.name in ANALYTICS_TOOL_NAMES]
        search_calls = [tc for tc in validated if tc.name == "search_jobs"]

        if cv_calls:
            primary = cv_calls[0]
            plan = tool_call_to_query_plan(primary)
            return RouterDecision(
                intent=QueryIntent.CV_MATCHING,
                confidence=0.96,
                reasoning="LLM tool router selected match_cv.",
                target_engine="CVMatcher",
                extracted_keywords=_extract_keywords_from_calls([primary]),
                plan=plan,
                mode="online",
                tool_calls=[primary],
            )

        if analytics_calls:
            kept_calls = [*analytics_calls, *search_calls[:1]]
            primary_plan = tool_call_to_query_plan(analytics_calls[0])
            names = ", ".join(tc.name for tc in kept_calls)
            target_engine = (
                "PandasAnalyticsEngine + HybridRAGRetriever"
                if search_calls
                else "PandasAnalyticsEngine"
            )
            return RouterDecision(
                intent=QueryIntent.COUNTING_ANALYTICS,
                confidence=0.96,
                reasoning=f"LLM tool router selected tool(s): {names}.",
                target_engine=target_engine,
                extracted_keywords=_extract_keywords_from_calls(kept_calls),
                plan=primary_plan,
                mode="online",
                tool_calls=kept_calls,
            )

        primary = search_calls[0]
        plan = tool_call_to_query_plan(primary)
        return RouterDecision(
            intent=QueryIntent.SEMANTIC_RETRIEVAL,
            confidence=0.96,
            reasoning="LLM tool router selected search_jobs.",
            target_engine="HybridRAGRetriever",
            extracted_keywords=_extract_keywords_from_calls([primary]),
            plan=plan,
            mode="online",
            tool_calls=[primary],
        )
