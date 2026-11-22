"""CV matching and missing skills gap analysis engine for CareerPilot."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel, Field
from qdrant_client import models

from careerpilot.cv_parser import CandidateProfile, CVParser
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.vector_store import CareerPilotVectorStore

logger = logging.getLogger(__name__)

# Curated Technical Skills Taxonomy with canonical names and regex aliases
TECHNICAL_SKILLS_TAXONOMY: dict[str, list[str]] = {
    # Languages
    "Python": [r"\bpython\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "Go": [r"\bgolang\b", r"\bgo\b(?!\s+(?:to|ahead|on|back|through|into))"],
    "Rust": [r"\brust\b"],
    "Java": [r"\bjava\b(?!\s*script)"],
    "C++": [r"\bc\+\+\b", r"\bcpp\b"],
    "C#": [r"\bc#\b", r"\bcsharp\b"],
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
    "TensorFlow": [r"\btensorflow\b", r"\btf\b"],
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
    """Matches candidate CVs against Qdrant job requirement chunks and performs gap analysis."""

    def __init__(
        self,
        vector_store: CareerPilotVectorStore,
        embedder: BGEM3Embedder,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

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

        # Extract target roles
        target_roles = []
        role_patterns = [
            r"machine\s+learning\s+engineer",
            r"ai\s+engineer",
            r"data\s+scientist",
            r"software\s+engineer",
            r"backend\s+engineer",
            r"full[- ]stack\s+engineer",
            r"devops\s+engineer",
        ]
        for rp in role_patterns:
            if re.search(rp, text, re.IGNORECASE):
                target_roles.append(re.sub(r"\\s\+", " ", rp).title())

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

        return CandidateProfile(
            candidate_name=candidate_name,
            summary=summary,
            technical_skills=languages_and_ml,
            tools_and_frameworks=tools_and_cloud,
            years_of_experience=years,
            experience_level=level,
            target_roles=target_roles,
            raw_text=text,
        )

    def match_cv(
        self,
        cv_source: str | Path | bytes | BinaryIO,
        filename: str | None = None,
        top_k: int = 10,
        remote_only: bool = False,
        section_filter: str | None = "requirements",
    ) -> CVMatchReport:
        """Run end-to-end CV matching and gap analysis against Qdrant collection."""
        profile = self.build_candidate_profile(cv_source, filename=filename)
        all_candidate_skills = set(profile.technical_skills + profile.tools_and_frameworks)

        # Construct search query string emphasizing candidate skills and target roles
        skills_str = ", ".join(all_candidate_skills)
        roles_str = " ".join(profile.target_roles) if profile.target_roles else "Software Engineer AI"
        query_text = f"Role: {roles_str}\nSkills: {skills_str}\nExperience: {profile.experience_level}"

        q_dense, q_sparse = self.embedder.embed_query(query_text)

        # Build optional filters
        filter_must = []
        if remote_only:
            filter_must.append(
                models.FieldCondition(key="remote_allowed", match=models.MatchValue(value=True))
            )
        if section_filter:
            filter_must.append(
                models.FieldCondition(key="section_type", match=models.MatchValue(value=section_filter))
            )

        filter_conditions = models.Filter(must=filter_must) if filter_must else None

        # Fetch candidate matches from Qdrant
        results = self.vector_store.search_hybrid(
            dense_query=q_dense,
            sparse_query=q_sparse,
            limit=top_k * 3,  # Fetch extra to aggregate across chunks
            filter_conditions=filter_conditions,
        )

        # Aggregate points by job_id to avoid redundant chunk matches from the same job
        seen_jobs: dict[str, Any] = {}
        for pt in results:
            jid = pt.payload.get("job_id")
            if not jid:
                continue
            if jid not in seen_jobs:
                seen_jobs[jid] = pt
            if len(seen_jobs) >= top_k:
                break

        # Perform skill gap analysis per job
        top_matches: list[SkillGapAnalysis] = []
        all_missing_skills: list[str] = []

        for pt in seen_jobs.values():
            p = pt.payload
            job_text = p.get("content", "") + " " + p.get("title", "")
            job_skills = set(extract_skills(job_text))

            matched = sorted(all_candidate_skills.intersection(job_skills))
            missing = sorted(job_skills.difference(all_candidate_skills))
            all_missing_skills.extend(missing)

            fit_pct = (
                (len(matched) / len(job_skills) * 100) if job_skills else 100.0
            )

            # Generate actionable recommendations
            recs = []
            if missing:
                high_priority_missing = missing[:3]
                recs.append(
                    f"Bridge the technical gap by acquiring experience in: {', '.join(high_priority_missing)}."
                )
            if profile.years_of_experience and p.get("experience_level") == "Mid-Senior level" and profile.years_of_experience < 3:
                recs.append("Highlight high-impact projects or leadership to qualify for Mid-Senior seniority.")
            if not recs:
                recs.append("Strong technical alignment. Tailor your resume to highlight matching deliverables.")

            analysis = SkillGapAnalysis(
                job_id=str(p.get("job_id")),
                title=p.get("title", ""),
                company_name=p.get("company_name", ""),
                location=p.get("location", ""),
                job_posting_url=p.get("job_posting_url", ""),
                work_type=p.get("work_type"),
                remote_allowed=bool(p.get("remote_allowed", False)),
                experience_level=p.get("experience_level"),
                match_score=float(pt.score),
                fit_percentage=round(fit_pct, 1),
                matched_skills=matched,
                missing_skills=missing,
                required_skills=sorted(job_skills),
                section_snippet=(p.get("content") or "")[:200],
                recommendations=recs,
            )
            top_matches.append(analysis)

        # Sort by combination of retrieval score and fit percentage
        top_matches.sort(key=lambda m: (m.fit_percentage, m.match_score), reverse=True)

        # Calculate common missing skills across matches
        missing_counts = Counter(all_missing_skills).most_common(5)

        return CVMatchReport(
            candidate_profile=profile,
            total_jobs_evaluated=len(top_matches),
            top_matches=top_matches,
            common_missing_skills=missing_counts,
        )
