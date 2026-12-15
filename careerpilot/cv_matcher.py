"""CV matching and missing skills gap analysis engine for CareerPilot."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

import httpx
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from careerpilot.cv_parser import CandidateProfile, CVParser
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.reranker import BGEReranker
from careerpilot.retriever import RetrievalFilter, build_qdrant_filter
from careerpilot.vector_store import CareerPilotVectorStore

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
    fit_percentage: float = Field(description="Percentage of required skills candidate meets (0-100)")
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
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker

    def build_candidate_profile(
        self,
        cv_source: str | Path | bytes | BinaryIO,
        filename: str | None = None,
    ) -> CandidateProfile:
        """Parse CV document and extract candidate skills and baseline profile."""
        text = CVParser.extract_text_from_file(cv_source, filename=filename)
        skills = extract_skills(text)

        # Distinguish languages/ML vs tools/cloud
        languages_and_ml: list[str] = []
        tools_and_cloud: list[str] = []
        infra_categories = {
            "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
            "CI/CD", "Git", "Linux", "PostgreSQL", "MySQL", "MongoDB",
            "Redis", "Elasticsearch", "Qdrant", "Pinecone", "Kafka", "Snowflake"
        }

        for skill in skills:
            if skill in infra_categories:
                tools_and_cloud.append(skill)
            else:
                languages_and_ml.append(skill)

        # Heuristic years of experience detection
        exp_match = re.search(r"(\d+)\+?\s+years?(?:\s+of)?\s+experience", text, re.IGNORECASE)
        years = float(exp_match.group(1)) if exp_match else None

        # Infer seniority level
        if years:
            if years >= 5:
                level = "Mid-Senior level"
            elif years >= 2:
                level = "Associate"
            else:
                level = "Entry level"
        else:
            if re.search(r"\bsenior\b|\blead\b|\bprincipal\b", text, re.IGNORECASE):
                level = "Mid-Senior level"
            else:
                level = "Entry level"

        # Extract target roles with acronym-preserving canonical labels
        target_roles = []
        role_patterns: list[tuple[str, str]] = [
            (r"\bmachine\s+learning\s+engineer\b", "Machine Learning Engineer"),
            (r"\bai\s+engineer\b", "AI Engineer"),
            (r"\bml\s+engineer\b", "ML Engineer"),
            (r"\bnlp\s+engineer\b", "NLP Engineer"),
            (r"\bdata\s+scientist\b", "Data Scientist"),
            (r"\bsoftware\s+engineer\b", "Software Engineer"),
            (r"\bbackend\s+engineer\b", "Backend Engineer"),
            (r"\bfull[- ]stack\s+engineer\b", "Full-Stack Engineer"),
            (r"\bdevops\s+engineer\b", "DevOps Engineer"),
            (r"\bsite\s+reliability\s+engineer\b", "Site Reliability Engineer"),
            (r"\bsre\b", "SRE"),
            (r"\bqa\s+engineer\b", "QA Engineer"),
            (r"\bui/ux\s+engineer\b", "UI/UX Engineer"),
            (r"\bui/ux\s+designer\b", "UI/UX Designer"),
        ]
        for rp, label in role_patterns:
            if re.search(rp, text, re.IGNORECASE):
                target_roles.append(label)

        summary = text[:300].strip().replace("\n", " ") + "..."

        # Heuristic candidate name detection: first non-header, non-contact line
        candidate_name = None
        for line in text.splitlines():
            line_clean = line.strip()
            if not line_clean or line_clean.startswith("---") or line_clean.lower().startswith("page"):
                continue
            if len(line_clean) < 50 and not any(
                kw in line_clean.lower()
                for kw in ["summary", "curriculum", "resume", "@", "http", "phone", "(+", "github", "linkedin", "education"]
            ):
                candidate_name = line_clean
                break

        if not candidate_name and filename:
            stem = Path(filename).stem.replace("_", " ").replace("-", " ")
            stem_clean = re.sub(r"(?i)\b(resume|cv)\b", "", stem).strip().title()
            if stem_clean:
                candidate_name = stem_clean

        education = CVParser.extract_education(text)

        return CandidateProfile(
            candidate_name=candidate_name,
            summary=summary,
            technical_skills=languages_and_ml,
            tools_and_frameworks=tools_and_cloud,
            years_of_experience=years,
            experience_level=level,
            education=education,
            target_roles=target_roles,
            raw_text=text,
        )

    @staticmethod
    def build_match_query(profile: CandidateProfile) -> str:
        """Build an unbiased semantic query from detected roles, skills, and resume excerpt."""
        parts: list[str] = []
        if profile.target_roles:
            parts.append(f"Role: {', '.join(profile.target_roles)}")

        all_skills = sorted(set(profile.technical_skills + profile.tools_and_frameworks))
        if all_skills:
            parts.append(f"Skills: {', '.join(all_skills)}")

        if profile.experience_level:
            parts.append(f"Experience: {profile.experience_level}")

        cleaned_raw = re.sub(r"---\s*Page\s+\d+\s*---", " ", profile.raw_text or "")
        cleaned_raw = re.sub(r"\s+", " ", cleaned_raw).strip()
        if cleaned_raw:
            excerpt = cleaned_raw[:600].strip()
            parts.append(f"Resume Excerpt: {excerpt}")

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
        remote_allowed: bool | None = None,
        experience_level: str | None = None,
    ) -> CVMatchReport:
        """Run end-to-end CV matching and gap analysis against Qdrant collection."""
        profile = self.build_candidate_profile(cv_source, filename=filename)
        all_candidate_skills = set(profile.technical_skills + profile.tools_and_frameworks)

        query_text = self.build_match_query(profile)
        q_dense, q_sparse = self.embedder.embed_query(query_text)

        effective_remote = True if remote_only else remote_allowed
        filter_conditions = build_qdrant_filter(
            RetrievalFilter(
                location=location,
                remote_allowed=effective_remote,
                experience_level=experience_level,
                section_type=section_filter,
            )
        )

        # Over-fetch across sections so job_id deduplication retains >= top_k distinct jobs
        prefetch_limit = max(top_k * 8, 50) if section_filter is None else max(top_k * 5, 30)
        results = self.vector_store.search_hybrid(
            dense_query=q_dense,
            sparse_query=q_sparse,
            limit=prefetch_limit,
            filter_conditions=filter_conditions,
        )

        # Deduplicate by job_id while keeping all retrieved chunks per job
        candidate_pool_limit = max(top_k * 3, 20)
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
                query=query_text,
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
            full_job_text = f"{title} {entry['aggregated_content']}".strip()
            job_skills = set(extract_skills(full_job_text))

            matched = sorted(all_candidate_skills.intersection(job_skills))
            missing = sorted(job_skills.difference(all_candidate_skills))

            # Never assign 100.0% fit to jobs with zero extracted taxonomy skills
            fit_pct = (len(matched) / len(job_skills) * 100.0) if job_skills else 0.0

            # Generate actionable recommendations
            recs = []
            if missing:
                high_priority_missing = missing[:3]
                recs.append(
                    f"Bridge the technical gap by acquiring experience in: {', '.join(high_priority_missing)}."
                )
            if (
                profile.years_of_experience
                and p.get("experience_level") == "Mid-Senior level"
                and profile.years_of_experience < 3
            ):
                recs.append(
                    "Highlight high-impact projects or leadership to qualify for Mid-Senior seniority."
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

            rerank_score = rerank_scores.get(jid_str)
            snippet_source = entry["rerank_content"] or p.get("content") or ""
            analysis = SkillGapAnalysis(
                job_id=jid_str,
                title=title,
                company_name=p.get("company_name", ""),
                location=p.get("location", ""),
                job_posting_url=p.get("job_posting_url", ""),
                work_type=p.get("work_type"),
                remote_allowed=bool(p.get("remote_allowed", False)),
                experience_level=p.get("experience_level"),
                match_score=float(entry["best_score"]),
                rerank_score=rerank_score,
                fit_percentage=round(fit_pct, 1),
                matched_skills=matched,
                missing_skills=missing,
                required_skills=sorted(job_skills),
                section_snippet=snippet_source[:200],
                recommendations=recs,
            )

            has_verified_match = 1 if matched else 0
            if rerank_score is not None:
                blended = 0.6 * fit_pct + 0.4 * self._sigmoid_pct(rerank_score)
                sort_key: tuple[Any, ...] = (
                    has_verified_match,
                    blended,
                    fit_pct,
                    rerank_score,
                    float(entry["best_score"]),
                )
            else:
                sort_key = (
                    has_verified_match,
                    fit_pct,
                    float(entry["best_score"]),
                )

            scored_matches.append((sort_key, analysis))

        scored_matches.sort(key=lambda item: item[0], reverse=True)
        evaluated_matches = [item[1] for item in scored_matches]
        top_matches = evaluated_matches[:top_k]

        # Calculate common missing skills across returned top matches
        all_missing_skills: list[str] = []
        for m in top_matches:
            all_missing_skills.extend(m.missing_skills)
        missing_counts = Counter(all_missing_skills).most_common(5)

        return CVMatchReport(
            candidate_profile=profile,
            total_jobs_evaluated=len(evaluated_matches),
            top_matches=top_matches,
            common_missing_skills=missing_counts,
        )
