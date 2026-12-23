"""CV matching and missing skills gap analysis engine for CareerPilot."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, Literal

import httpx
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from careerpilot.config import Settings, get_settings, resolve_runtime_mode
from careerpilot.cv_parser import CandidateProfile, CVParser, strip_page_markers
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.reranker import BGEReranker
from careerpilot.retriever import RetrievalFilter, build_qdrant_filter, normalize_locations
from careerpilot.vector_store import CareerPilotVectorStore

if TYPE_CHECKING:
    from careerpilot.gemini_synthesizer import GeminiSynthesizer

logger = logging.getLogger(__name__)

# Curated Technical Skills Taxonomy with canonical names and regex aliases
TECHNICAL_SKILLS_TAXONOMY: dict[str, list[str]] = {
    # Languages
    "Python": [r"\bpython\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "Go": [
        r"\bgolang\b",
        r"(?-i:(?<![-\w])Go(?![-\w])(?!\s+(?:to|ahead|on|back|through|into)\b))",
    ],
    "Rust": [r"\brust\b"],
    "Java": [r"\bjava\b(?!\s*script)"],
    "C++": [r"(?<![-\w])c\+\+(?![-\w])", r"\bcpp\b"],
    "C#": [r"(?<![-\w])c#(?![-\w])", r"\bcsharp\b"],
    "Ruby": [r"\bruby\b"],
    "PHP": [r"\bphp\b"],
    "Swift": [r"\bswift\b"],
    "Kotlin": [r"\bkotlin\b"],
    "Scala": [r"\bscala\b"],
    "SQL": [r"\bsql\b"],
    "R": [r"\br\s+(?:programming|language|scripting)\b"],
    "Bash": [r"\bbash\b", r"\bshell\s+scripting\b"],
    # AI & Machine Learning
    "PyTorch": [r"\bpytorch\b", r"\btorch\b"],
    "TensorFlow": [r"\btensorflow\b", r"(?<![-\w])tf(?![-\w])"],
    "Keras": [r"\bkeras\b"],
    "Scikit-Learn": [r"\bscikit[- ]learn\b", r"\bsklearn\b"],
    "Hugging Face": [r"\bhugging\s*face\b", r"\btransformers\b"],
    "LangChain": [r"\blangchain\b"],
    "LlamaIndex": [r"\bllamaindex\b", r"\bllama-index\b"],
    "LLM": [r"\bllm\b", r"\bllms\b", r"\blarge\s+language\s+models?\b"],
    "RAG": [r"\brag\b", r"\bretrieval[- ]augmented\s+generation\b"],
    "Fine-tuning": [r"\bfine[- ]tuning\b", r"\bfine[- ]tuned\b"],
    "Computer Vision": [r"\bcomputer\s+vision\b", r"\bopencv\b"],
    "NLP": [r"\bnlp\b", r"\bnatural\s+language\s+processing\b"],
    "Deep Learning": [r"\bdeep\s+learning\b"],
    "Machine Learning": [r"\bmachine\s+learning\b", r"\bml\b(?!\s+(?:intern|internship|engineer|role|position|job))"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "Gradio": [r"\bgradio\b"],
    # Web Frameworks
    "FastAPI": [r"\bfastapi\b"],
    "Flask": [r"\bflask\b"],
    "Django": [r"\bdjango\b"],
    "React": [r"\breact\b", r"\breact\.?js\b"],
    "Next.js": [r"\bnext\.?js\b", r"\bnextjs\b"],
    "Node.js": [r"\bnode\.?js\b", r"\bnodejs\b"],
    "Vue": [r"\bvue\b", r"\bvue\.?js\b"],
    "Angular": [r"\bangular\b"],
    "Express": [r"\bexpress\.?js\b", r"\bexpress\b(?!\s+(?:mail|shipping|lane))"],
    "Spring Boot": [r"\bspring\s+boot\b", r"\bspring\s+framework\b"],
    # Cloud, DevOps & Infrastructure
    "Docker": [r"\bdocker\b", r"\bcontainerization\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "AWS": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
    "Azure": [r"\bazure\b", r"\bmicrosoft\s+azure\b"],
    "Terraform": [r"\bterraform\b"],
    "CI/CD": [r"\bci[/-]cd\b", r"\bcontinuous\s+integration\b"],
    "Git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "Linux": [r"\blinux\b", r"\bunix\b"],
    # Databases & Storage
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "MySQL": [r"\bmysql\b"],
    "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
    "Redis": [r"\bredis\b"],
    "Elasticsearch": [r"\belasticsearch\b", r"\belastic\s+search\b"],
    "Qdrant": [r"\bqdrant\b"],
    "Pinecone": [r"\bpinecone\b"],
    "Milvus": [r"\bmilvus\b"],
    "Kafka": [r"\bkafka\b", r"\bapache\s+kafka\b"],
    "Apache Spark": [r"\bspark\b", r"\bapache\s+spark\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "BigQuery": [r"\bbigquery\b"],
}

COMPILED_PATTERNS = {
    skill: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for skill, patterns in TECHNICAL_SKILLS_TAXONOMY.items()
}


def extract_skills(text: str) -> list[str]:
    """Extract canonical technical skills from free-form text using regex taxonomy."""
    if not text:
        return []
    found_skills: set[str] = set()
    for skill, compiled_list in COMPILED_PATTERNS.items():
        for pattern in compiled_list:
            if pattern.search(text):
                found_skills.add(skill)
                break
    return sorted(found_skills)


def normalize_candidate_skills(skills: list[str]) -> list[str]:
    """Normalize extracted skill strings to canonical taxonomy names, keeping unmatched originals."""
    normalized: list[str] = []
    seen_lower: set[str] = set()
    for raw in skills:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        canonical_hits = extract_skills(cleaned)
        targets = canonical_hits if canonical_hits else [cleaned]
        for item in targets:
            key = item.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                normalized.append(item)
    return sorted(normalized)


SENIORITY_LEVEL_ORDER: dict[str, int] = {
    "internship": 0,
    "entry level": 1,
    "associate": 2,
    "mid-senior level": 3,
    "director": 4,
    "executive": 4,
}

_TITLE_SENIORITY_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (
        re.compile(
            r"\b(?:director|head|vp|vice\s+president|principal|staff|executive|chief|cto|cio|ceo|ciso)\b",
            re.IGNORECASE,
        ),
        4,
    ),
    (
        re.compile(
            r"\b(?:senior|lead|manager|mid[- ]?senior)\b|(?<!\w)sr\.?(?!\w)",
            re.IGNORECASE,
        ),
        3,
    ),
    (re.compile(r"\bassociate\b", re.IGNORECASE), 2),
    (
        re.compile(
            r"\b(?:entry[- ]level|junior|new\s+grad)\b|(?<!\w)jr\.?(?!\w)",
            re.IGNORECASE,
        ),
        1,
    ),
    (re.compile(r"\bintern(?:ship)?\b", re.IGNORECASE), 0),
]


def map_experience_level(level: str | None) -> int | None:
    """Map a canonical experience_level label to an ordinal rank (0..4), or None if unknown."""
    if not level:
        return None
    normalized = level.strip().lower()
    if not normalized:
        return None
    if normalized in SENIORITY_LEVEL_ORDER:
        return SENIORITY_LEVEL_ORDER[normalized]
    for pattern, rank in _TITLE_SENIORITY_PATTERNS:
        if pattern.search(normalized):
            return rank
    return None


def classify_job_seniority(experience_level: str | None, title: str | None = None) -> int | None:
    """Resolve a job posting's ordinal seniority level (0..4) from experience_level and title."""
    field_rank = map_experience_level(experience_level)
    title_rank: int | None = None
    if title:
        for pattern, rank in _TITLE_SENIORITY_PATTERNS:
            if pattern.search(title):
                title_rank = rank if title_rank is None else max(title_rank, rank)
    if field_rank is not None and title_rank is not None:
        return max(field_rank, title_rank)
    return title_rank if title_rank is not None else field_rank


def compute_seniority_factor(
    candidate_level: str | None,
    job_experience_level: str | None,
    job_title: str | None = None,
    settings: Settings | None = None,
) -> tuple[float, Literal["match", "stretch"]]:
    """Compute multiplicative seniority factor and match label ('match' or 'stretch')."""
    cand_rank = map_experience_level(candidate_level)
    job_rank = classify_job_seniority(job_experience_level, job_title)
    if cand_rank is None or job_rank is None:
        return 1.0, "match"

    gap = job_rank - cand_rank
    if gap <= 0:
        return 1.0, "match"

    cfg = settings or get_settings()
    if gap == 1:
        return float(cfg.cv_seniority_penalty_gap1), "match"
    if gap == 2:
        return float(cfg.cv_seniority_penalty_gap2), "stretch"
    return float(cfg.cv_seniority_penalty_gap3), "stretch"


def compute_calibrated_fit(
    matched_count: int,
    required_count: int,
    shrinkage_prior: int = 2,
) -> float:
    """Compute shrinkage-calibrated skill fit percentage (0-100)."""
    if required_count <= 0 or matched_count <= 0:
        return 0.0
    prior = max(0, shrinkage_prior)
    return (matched_count / (required_count + prior)) * 100.0


class SkillGapAnalysis(BaseModel):
    """Detailed gap analysis for a single candidate-job match."""

    job_id: str
    title: str
    company_name: str
    location: str
    job_posting_url: str
    work_type: str | None = None
    remote_allowed: bool = False
    experience_level: str | None = None
    match_score: float = Field(description="Retrieval relevance score (RRF)")
    rerank_score: float | None = Field(
        default=None,
        description="Optional cross-encoder rerank logit score",
    )
    fit_percentage: float = Field(
        description="Shrinkage-calibrated percentage of required skills used for ranking (0-100)"
    )
    fit_display_pct: float = Field(
        default=0.0,
        description="Plain matched/required skill match percentage for UI display (0-100)",
    )
    required_count: int = Field(
        default=0,
        description="Count of recognized required technical skills in the job posting",
    )
    seniority_match: Literal["match", "stretch"] = Field(
        default="match",
        description="Whether job seniority aligns with candidate level ('match' or 'stretch')",
    )
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    section_snippet: str = ""
    recommendations: list[str] = Field(default_factory=list)


class CVMatchReport(BaseModel):
    """Overall candidate CV matching report across top job postings."""

    candidate_profile: CandidateProfile
    total_jobs_evaluated: int
    top_matches: list[SkillGapAnalysis]
    common_missing_skills: list[tuple[str, int]] = Field(
        default_factory=list,
        description="Most frequent skills missing across top matches (skill, count)",
    )
    mode: Literal["online", "offline"] = "online"
    offline_reason: str | None = None
    filters_applied: bool = False
    skills_evaluated: bool = True


class CVMatcher:
    """Matches candidate CVs against Qdrant job chunks and performs skill gap analysis."""

    _SECTION_PRIORITY: ClassVar[dict[str, int]] = {
        "requirements": 0,
        "responsibilities": 1,
        "general": 2,
        "about": 3,
        "benefits": 4,
    }

    def __init__(
        self,
        vector_store: CareerPilotVectorStore,
        embedder: BGEM3Embedder,
        reranker: BGEReranker | None = None,
        settings: Settings | None = None,
        synthesizer: GeminiSynthesizer | None = None,
        offline: bool | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings or get_settings()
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
    def _fallback_name_from_filename(filename: str | None) -> str | None:
        if not filename:
            return None
        stem = Path(filename).stem.replace("_", " ").replace("-", " ")
        parts = [p for p in stem.split() if p.lower() not in {"resume", "cv"}]
        return " ".join(parts).title() if parts else None

    def build_candidate_profile(
        self,
        cv_source: str | Path | bytes | BinaryIO,
        filename: str | None = None,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> CandidateProfile:
        """Parse CV document via LLM structured extraction when online, or return raw text profile offline."""
        text = CVParser.extract_text_from_file(cv_source, filename=filename)
        synth = self._get_synthesizer(synthesizer)
        runtime_mode, _ = resolve_runtime_mode(
            offline_override=self._offline,
            llm_configured=synth.is_configured,
        )

        if runtime_mode == "online":
            llm_profile = CVParser.extract_profile_with_llm(
                text,
                synthesizer=synth,
                filename=filename,
            )
            if llm_profile is not None:
                return llm_profile

        cleaned = " ".join(strip_page_markers(text).split())
        summary = (cleaned[:300].strip() + "...") if len(cleaned) > 300 else cleaned
        return CandidateProfile(
            candidate_name=self._fallback_name_from_filename(filename),
            summary=summary,
            technical_skills=[],
            tools_and_frameworks=[],
            years_of_experience=None,
            experience_level="",
            education=[],
            target_roles=[],
            raw_text=text,
        )

    @staticmethod
    def build_match_query(profile: CandidateProfile) -> str:
        """Build a full-length semantic match query with no character truncation."""
        parts: list[str] = []
        if profile.target_roles:
            parts.append(f"Role: {', '.join(profile.target_roles)}")

        all_skills = sorted(set(profile.technical_skills + profile.tools_and_frameworks))
        if all_skills:
            parts.append(f"Skills: {', '.join(all_skills)}")

        if profile.experience_level:
            parts.append(f"Experience: {profile.experience_level}")

        cleaned_raw = " ".join(strip_page_markers(profile.raw_text or "").split()).strip()
        if cleaned_raw:
            parts.append(f"Resume: {cleaned_raw}" if parts else cleaned_raw)

        return "\n".join(parts) if parts else profile.summary

    def _fetch_job_chunks(self, job_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Look up all indexed chunks for matched job_ids via Qdrant payload scroll."""
        getter = getattr(self.vector_store, "get_chunks_by_job_ids", None)
        if not callable(getter):
            return {}
        try:
            res = getter(job_ids)
        except (
            ApiException,
            ResponseHandlingException,
            httpx.HTTPError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as exc:
            logger.debug("Qdrant payload chunk lookup failed: %s", exc)
            return {}
        return res if isinstance(res, dict) else {}

    @staticmethod
    def _merge_job_chunks(
        retrieved_chunks: list[dict[str, Any]],
        looked_up_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Deduplicate and merge retrieved chunks with full payload chunks for a job."""
        merged: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for chunk in [*looked_up_chunks, *retrieved_chunks]:
            cid = str(chunk.get("chunk_id") or "")
            content = str(chunk.get("content") or chunk.get("text") or "").strip()
            key = (cid, content[:100])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(chunk)
        merged.sort(key=lambda c: int(c.get("chunk_index", 0) or 0))
        return merged

    @staticmethod
    def _sigmoid_pct(score: float) -> float:
        """Convert an unbounded reranker logit into a 0-100 percentage score."""
        clamped = max(-50.0, min(50.0, float(score)))
        return 100.0 / (1.0 + math.exp(-clamped))

    def match_cv(
        self,
        cv_source: str | Path | bytes | BinaryIO,
        filename: str | None = None,
        top_k: int = 10,
        remote_only: bool = False,
        section_filter: str | None = None,
        location: str | None = None,
        locations: list[str] | None = None,
        remote_allowed: bool | None = None,
        experience_level: str | None = None,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> CVMatchReport:
        """Run end-to-end CV matching and gap analysis (or unfiltered-profile offline search)."""
        text = CVParser.extract_text_from_file(cv_source, filename=filename)
        synth = self._get_synthesizer(synthesizer)
        runtime_mode, offline_reason = resolve_runtime_mode(
            offline_override=self._offline,
            llm_configured=synth.is_configured,
        )

        profile: CandidateProfile | None = None
        if runtime_mode == "online":
            profile = CVParser.extract_profile_with_llm(
                text,
                synthesizer=synth,
                filename=filename,
            )
            if profile is None:
                runtime_mode = "offline"
                offline_reason = "llm_unavailable"

        skills_evaluated = runtime_mode == "online" and profile is not None
        if profile is None:
            cleaned = " ".join(strip_page_markers(text).split())
            summary = (cleaned[:300].strip() + "...") if len(cleaned) > 300 else cleaned
            profile = CandidateProfile(
                candidate_name=self._fallback_name_from_filename(filename),
                summary=summary,
                technical_skills=[],
                tools_and_frameworks=[],
                years_of_experience=None,
                experience_level="",
                education=[],
                target_roles=[],
                raw_text=text,
            )

        all_candidate_skills_lower = {
            s.lower()
            for s in normalize_candidate_skills(
                profile.technical_skills + profile.tools_and_frameworks
            )
        }

        query_text = self.build_match_query(profile)
        q_dense, q_sparse = self.embedder.embed_query(
            query_text,
            max_length=self.settings.cv_embed_max_length,
        )

        effective_remote = True if remote_only else remote_allowed
        loc_list = normalize_locations(location=location, locations=locations)
        filters_applied = any(
            [
                bool(loc_list),
                effective_remote is not None,
                bool(experience_level),
                bool(section_filter),
            ]
        )
        filter_conditions = build_qdrant_filter(
            RetrievalFilter(
                location=loc_list[0] if len(loc_list) == 1 else None,
                locations=loc_list if len(loc_list) > 1 else None,
                remote_allowed=effective_remote,
                experience_level=experience_level,
                section_type=section_filter,
            )
        )

        # Over-fetch across sections so job_id deduplication retains a large candidate pool
        # before seniority down-weighting and final top_k selection.
        candidate_pool_limit = max(top_k * 3, self.settings.cv_candidate_pool_size)
        prefetch_limit = (
            max(candidate_pool_limit * 5, 100)
            if section_filter is None
            else max(candidate_pool_limit * 3, 60)
        )
        results = self.vector_store.search_hybrid(
            dense_query=q_dense,
            sparse_query=q_sparse,
            limit=prefetch_limit,
            filter_conditions=filter_conditions,
        )

        # Deduplicate by job_id while keeping all retrieved chunks per job
        job_entries: dict[str, dict[str, Any]] = {}
        for pt in results:
            payload = dict(pt.payload or {})
            jid = payload.get("job_id")
            if not jid:
                continue
            jid_str = str(jid)
            pt_score = float(pt.score) if pt.score is not None else 0.0
            if jid_str not in job_entries:
                if len(job_entries) >= candidate_pool_limit:
                    continue
                job_entries[jid_str] = {
                    "rep_payload": payload,
                    "best_score": pt_score,
                    "retrieved_chunks": [payload],
                }
            else:
                job_entries[jid_str]["retrieved_chunks"].append(payload)
                if pt_score > job_entries[jid_str]["best_score"]:
                    job_entries[jid_str]["best_score"] = pt_score
                    job_entries[jid_str]["rep_payload"] = payload

        if not job_entries:
            return CVMatchReport(
                candidate_profile=profile,
                total_jobs_evaluated=0,
                top_matches=[],
                common_missing_skills=[],
                mode=runtime_mode,  # type: ignore[arg-type]
                offline_reason=offline_reason,
                filters_applied=filters_applied,
                skills_evaluated=skills_evaluated,
            )

        # Aggregate all chunks per matched job_id from Qdrant payloads
        looked_up_by_job = self._fetch_job_chunks(list(job_entries.keys()))
        for jid_str, entry in job_entries.items():
            merged_chunks = self._merge_job_chunks(
                retrieved_chunks=entry["retrieved_chunks"],
                looked_up_chunks=looked_up_by_job.get(jid_str, []),
            )
            entry["all_chunks"] = merged_chunks

            chunk_texts = [
                str(c.get("content") or c.get("text") or "").strip()
                for c in merged_chunks
                if (c.get("content") or c.get("text"))
            ]
            entry["aggregated_content"] = " ".join(chunk_texts).strip()

            rep_chunk_id = str(entry["rep_payload"].get("chunk_id") or "")
            prioritized_chunks = sorted(
                merged_chunks,
                key=lambda c: (
                    self._SECTION_PRIORITY.get(str(c.get("section_type", "general")).lower(), 2),
                    0 if str(c.get("chunk_id") or "") == rep_chunk_id else 1,
                    int(c.get("chunk_index", 0) or 0),
                ),
            )
            prioritized_texts = [
                str(c.get("content") or c.get("text") or "").strip()
                for c in prioritized_chunks
                if (c.get("content") or c.get("text"))
            ]
            entry["rerank_content"] = " ".join(prioritized_texts).strip()
            entry["lead_chunk"] = prioritized_chunks[0] if prioritized_chunks else entry["rep_payload"]

        # Optional Stage-2 reranking against the candidate profile query
        rerank_scores: dict[str, float] = {}
        if self.reranker is not None:
            rerank_query = query_text
            if not skills_evaluated:
                offline_skills = extract_skills(profile.raw_text or "")
                if offline_skills:
                    rerank_query = f"Skills: {', '.join(offline_skills)}"

            rerank_inputs: list[dict[str, Any]] = []
            for jid_str, entry in job_entries.items():
                rep = dict(entry["rep_payload"])
                lead = entry["lead_chunk"]
                rep["job_id"] = jid_str
                rep["hybrid_score"] = entry["best_score"]
                rep["section_type"] = lead.get("section_type", rep.get("section_type", "general"))
                rep["section_title"] = lead.get("section_title", "")
                if entry["rerank_content"]:
                    rep["content"] = entry["rerank_content"]
                rerank_inputs.append(rep)

            reranked = self.reranker.rerank(
                query=rerank_query,
                candidate_chunks=rerank_inputs,
                top_k=len(rerank_inputs),
                max_chunks_per_job=1,
            )
            for item in reranked:
                item_jid = item.get("job_id")
                if item_jid is not None and "rerank_score" in item and item["rerank_score"] is not None:
                    rerank_scores[str(item_jid)] = float(item["rerank_score"])

        # Perform skill gap analysis per job using aggregated text across all sections
        scored_matches: list[tuple[tuple[Any, ...], SkillGapAnalysis]] = []

        for jid_str, entry in job_entries.items():
            p = entry["rep_payload"]
            title = str(p.get("title", "") or "")
            job_experience_level = p.get("experience_level")
            rerank_score = rerank_scores.get(jid_str)
            snippet_source = entry["rerank_content"] or p.get("content") or ""

            if skills_evaluated:
                full_job_text = f"{title} {entry['aggregated_content']}".strip()
                job_skills = set(extract_skills(full_job_text))

                matched = sorted(s for s in job_skills if s.lower() in all_candidate_skills_lower)
                missing = sorted(s for s in job_skills if s.lower() not in all_candidate_skills_lower)
                required_skills = sorted(job_skills)
                required_count = len(required_skills)

                # Shrinkage-calibrated fit score prevents small skill lists from inflating ranking,
                # while fit_display_pct exposes plain matched/required % for UI display.
                fit_pct = compute_calibrated_fit(
                    matched_count=len(matched),
                    required_count=required_count,
                    shrinkage_prior=self.settings.cv_fit_shrinkage_prior,
                )
                fit_display_pct = (len(matched) / required_count * 100.0) if required_count > 0 else 0.0

                seniority_factor, seniority_match = compute_seniority_factor(
                    candidate_level=profile.experience_level,
                    job_experience_level=job_experience_level,
                    job_title=title,
                    settings=self.settings,
                )

                # Generate actionable recommendations
                recs: list[str] = []
                if missing:
                    high_priority_missing = missing[:3]
                    recs.append(
                        f"Bridge the technical gap by acquiring experience in: {', '.join(high_priority_missing)}."
                    )
                if seniority_match == "stretch":
                    recs.append(
                        "Stretch role for your current experience level; highlight high-impact projects or leadership to bridge the seniority gap."
                    )
                if not recs:
                    if job_skills:
                        recs.append(
                            "Strong technical alignment. Tailor your resume to highlight matching deliverables."
                        )
                    else:
                        recs.append(
                            "No canonical technical skills detected in posting; review full description for domain qualifications."
                        )
                has_verified_match = 1 if matched else 0
            else:
                matched = []
                missing = []
                required_skills = []
                required_count = 0
                fit_pct = 0.0
                fit_display_pct = 0.0
                seniority_factor = 1.0
                seniority_match = "match"
                recs = []
                has_verified_match = 0

            analysis = SkillGapAnalysis(
                job_id=jid_str,
                title=title,
                company_name=p.get("company_name", ""),
                location=p.get("location", ""),
                job_posting_url=p.get("job_posting_url", ""),
                work_type=p.get("work_type"),
                remote_allowed=bool(p.get("remote_allowed", False)),
                experience_level=job_experience_level,
                match_score=float(entry["best_score"]),
                rerank_score=rerank_score,
                fit_percentage=round(fit_pct, 1),
                fit_display_pct=round(fit_display_pct, 1),
                required_count=required_count,
                seniority_match=seniority_match,
                matched_skills=matched,
                missing_skills=missing,
                required_skills=required_skills,
                section_snippet=snippet_source[:200],
                recommendations=recs,
            )

            relevance = (
                self._sigmoid_pct(rerank_score)
                if rerank_score is not None
                else float(entry["best_score"])
            )
            combined_score = relevance * seniority_factor
            sort_key: tuple[Any, ...] = (
                has_verified_match,
                combined_score,
                fit_pct,
                rerank_score if rerank_score is not None else float(entry["best_score"]),
                float(entry["best_score"]),
            )

            scored_matches.append((sort_key, analysis))

        scored_matches.sort(key=lambda item: item[0], reverse=True)
        evaluated_matches = [item[1] for item in scored_matches]
        top_matches = evaluated_matches[:top_k]

        # Calculate common missing skills across returned top matches
        missing_counts: list[tuple[str, int]] = []
        if skills_evaluated:
            all_missing_skills: list[str] = []
            for m in top_matches:
                all_missing_skills.extend(m.missing_skills)
            missing_counts = Counter(all_missing_skills).most_common(5)

        return CVMatchReport(
            candidate_profile=profile,
            total_jobs_evaluated=len(evaluated_matches),
            top_matches=top_matches,
            common_missing_skills=missing_counts,
            mode=runtime_mode,  # type: ignore[arg-type]
            offline_reason=offline_reason,
            filters_applied=filters_applied,
            skills_evaluated=skills_evaluated,
        )
