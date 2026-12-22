"""Section-aware job description chunker and metadata enricher for CareerPilot."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Canonical section categories and regex patterns for detection
SECTION_CATEGORIES: dict[str, list[str]] = {
    "responsibilities": [
        r"key\s+responsibilities",
        r"primary\s+responsibilities",
        r"core\s+responsibilities",
        r"essential\s+responsibilities",
        r"responsibilities",
        r"key\s+duties",
        r"primary\s+duties",
        r"duties\s+and\s+responsibilities",
        r"duties",
        r"what\s+you(?:\'ll|\s+will)\s+do(?:ing)?",
        r"what\s+you\s+will\s+be\s+doing",
        r"role\s+responsibilities",
        r"role\s+overview",
        r"role\s+description",
        r"the\s+role",
        r"day[- ]to[- ]day",
        r"your\s+mission",
        r"scope\s+of\s+work",
        r"scope\s+and\s+impact",
        r"essential\s+functions",
        r"tasks\s+and\s+responsibilities",
    ],
    "requirements": [
        r"key\s+qualifications",
        r"minimum\s+qualifications",
        r"basic\s+qualifications",
        r"preferred\s+qualifications",
        r"required\s+qualifications",
        r"desired\s+qualifications",
        r"qualifications",
        r"key\s+requirements",
        r"minimum\s+requirements",
        r"basic\s+requirements",
        r"preferred\s+requirements",
        r"required\s+requirements",
        r"requirements",
        r"required\s+skills(?:\s+and\s+experience)?",
        r"desired\s+skills(?:\s+and\s+experience)?",
        r"technical\s+skills",
        r"key\s+skills",
        r"skills\s+required",
        r"skills(?:\s*[:\-])",
        r"what\s+you(?:\'ll|\s+will)\s+need",
        r"what\s+you\s+need",
        r"who\s+you\s+are",
        r"what\s+we(?:\'re|\s+are)\s+looking\s+for",
        r"must[- ]haves?",
        r"experience\s+required",
        r"prerequisites",
        r"what\s+you\s+bring",
        r"education\s+and\s+experience",
    ],
    "benefits": [
        r"what\s+we\s+offer",
        r"benefits\s+and\s+perks",
        r"perks\s+and\s+benefits",
        r"compensation\s+and\s+benefits",
        r"benefits",
        r"perks",
        r"compensation",
        r"why\s+join\s+us",
        r"why\s+work\s+with\s+us",
        r"total\s+rewards",
        r"what(?:\'s|\s+is)\s+in\s+it\s+for\s+you",
        r"pay\s+and\s+benefits",
        r"salary\s+and\s+benefits",
    ],
    "about": [
        r"about\s+us",
        r"about\s+the\s+company",
        r"about\s+the\s+team",
        r"who\s+we\s+are",
        r"company\s+overview",
        r"company\s+description",
        r"our\s+mission",
        r"the\s+team",
        r"position\s+overview",
        r"job\s+overview",
        r"about\s+the\s+role",
        r"job\s+description",
        r"job\s+summary",
    ],
}

# Compile sorted patterns for normalization and detection
_all_patterns = []
for _pats in SECTION_CATEGORIES.values():
    _all_patterns.extend(sorted(_pats, key=lambda x: -len(x)))

_ALL_HEADINGS_REGEX = "|".join(_all_patterns)

_HEADING_PATTERNS = [
    (cat, re.compile(rf"(?:^|\n)(?P<header>(?:{'|'.join(sorted(pats, key=lambda x: -len(x)))}))\s*[:\-\n]", re.IGNORECASE))
    for cat, pats in SECTION_CATEGORIES.items()
]


def normalize_job_text(text: str) -> str:
    """Preprocess text to normalize section headings that lost line breaks during scraping."""
    if not text:
        return ""
    # 1. Add newline before heading if glued to preceding characters
    text = re.sub(
        rf"(?<=[a-z0-9.!?·•\-–])\s*({_ALL_HEADINGS_REGEX})(?=\b|[A-Z0-9:\-\s])",
        r"\n\1",
        text,
        flags=re.IGNORECASE,
    )
    # 2. Add colon and newline after heading if followed by capitalized word or digit
    text = re.sub(
        rf"(?:\n|^)({_ALL_HEADINGS_REGEX})\s*(?=[A-Z0-9])",
        r"\n\1:\n",
        text,
        flags=re.IGNORECASE,
    )
    # 3. Ensure trailing colon on headings that sit on their own line
    text = re.sub(
        rf"(?:\n|^)({_ALL_HEADINGS_REGEX})\s*\n",
        r"\n\1:\n",
        text,
        flags=re.IGNORECASE,
    )
    return text


def split_long_text(text: str, max_chars: int = 1600, overlap: int = 150) -> list[str]:
    """Split long section text into overlapping chunks respecting paragraphs, lists, and sentences.
    
    Ensures that no chunk exceeds max_chars.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Split into units by double newlines, single newlines, or list items
    raw_units = [p.strip() for p in re.split(r"\n+|(?<=[.!?])\s+(?=[•·\-\*]|\d+\.|\b[A-Z])", text) if p.strip()]
    if not raw_units:
        raw_units = [text]

    def sub_chunk_unit(u: str) -> list[str]:
        if len(u) <= max_chars:
            return [u]
        # Split unit into sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", u) if s.strip()]
        result = []
        curr = []
        curr_len = 0
        for s in sentences:
            if len(s) > max_chars:
                if curr:
                    result.append(" ".join(curr))
                    curr, curr_len = [], 0
                # Fallback: split long run-on sentences by words
                words = s.split()
                w_curr = []
                w_len = 0
                for w in words:
                    if w_len + len(w) + 1 <= max_chars or not w_curr:
                        w_curr.append(w)
                        w_len += len(w) + 1
                    else:
                        result.append(" ".join(w_curr))
                        w_curr = [w]
                        w_len = len(w)
                if w_curr:
                    result.append(" ".join(w_curr))
                continue

            if curr_len + len(s) + 1 <= max_chars or not curr:
                curr.append(s)
                curr_len += len(s) + 1
            else:
                result.append(" ".join(curr))
                curr = [s]
                curr_len = len(s)
        if curr:
            result.append(" ".join(curr))
        return result

    fine_units = []
    for u in raw_units:
        if len(u) > max_chars:
            fine_units.extend(sub_chunk_unit(u))
        else:
            fine_units.append(u)

    chunks = []
    current_chunk = []
    current_len = 0

    for u in fine_units:
        if current_len + len(u) + 1 <= max_chars or not current_chunk:
            current_chunk.append(u)
            current_len += len(u) + 1
        else:
            chunks.append("\n".join(current_chunk))
            # Start next chunk with overlap if feasible
            if (
                overlap > 0
                and len(current_chunk[-1]) <= overlap
                and len(current_chunk[-1]) + len(u) + 1 <= max_chars
            ):
                current_chunk = [current_chunk[-1], u]
                current_len = len(current_chunk[0]) + len(u) + 1
            else:
                current_chunk = [u]
                current_len = len(u)

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    return chunks


def extract_sections(description: str) -> list[dict[str, str]]:
    """Parse a job description into structured sections based on recognized headers."""
    text = normalize_job_text(description)
    if not text.strip():
        return []

    matches = []
    for category, pat in _HEADING_PATTERNS:
        for m in pat.finditer(text):
            matches.append((m.start("header"), m.end(), category, m.group("header").strip()))

    if not matches:
        return [{"section_type": "general", "section_title": "Overview", "content": text.strip()}]

    matches.sort(key=lambda x: x[0])
    deduped = []
    last_end = 0
    for start, end, category, header_text in matches:
        if start >= last_end:
            deduped.append((start, end, category, header_text))
            last_end = end

    sections: list[dict[str, str]] = []
    # If substantial text exists before the first heading, treat it as introductory context
    if deduped[0][0] > 60:
        intro = text[: deduped[0][0]].strip()
        if len(intro) > 30:
            sections.append({
                "section_type": "about",
                "section_title": "About / Summary",
                "content": intro,
            })

    for i, (start, end, category, header_text) in enumerate(deduped):
        next_start = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
        content = text[end:next_start].strip()
        if len(content) > 30:
            sections.append({
                "section_type": category,
                "section_title": header_text.title(),
                "content": content,
            })

    return sections if sections else [{"section_type": "general", "section_title": "Overview", "content": text.strip()}]


def build_context_header(job: dict[str, Any]) -> str:
    """Build a structured header prefix providing context to each chunk."""
    title = str(job.get("title", "")).strip()
    company = str(job.get("company_name", "")).strip()
    location = str(job.get("location", "")).strip()
    work_type = str(job.get("formatted_work_type") or job.get("work_type") or "").strip()
    exp_level = str(job.get("formatted_experience_level") or "").strip()
    remote = job.get("remote_allowed")
    remote_allowed = bool(remote == 1 or remote is True or str(remote).lower() == "true")

    header_lines = [f"Job Title: {title}"]
    if company:
        header_lines.append(f"Company: {company}")

    meta_parts = []
    if location:
        meta_parts.append(f"Location: {location}")
    if remote_allowed:
        meta_parts.append("Workplace: Remote")
    if work_type:
        meta_parts.append(f"Type: {work_type}")
    if exp_level:
        meta_parts.append(f"Experience: {exp_level}")
    if meta_parts:
        header_lines.append(" | ".join(meta_parts))

    return "\n".join(header_lines)


def chunk_job(
    job: dict[str, Any],
    max_chars: int = 1600,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Convert a single job posting into a list of section chunks enriched with payload metadata."""
    raw_desc = job.get("description", "")
    sections = extract_sections(raw_desc)

    job_id = str(job.get("job_id", "")).strip()
    title = str(job.get("title", "")).strip()
    company = str(job.get("company_name", "")).strip()
    location = str(job.get("location", "")).strip()
    work_type = str(job.get("formatted_work_type") or job.get("work_type") or "").strip()
    exp_level = str(job.get("formatted_experience_level") or "").strip()
    posting_url = str(job.get("job_posting_url", "")).strip()
    app_url = str(job.get("application_url", "")).strip()
    remote = job.get("remote_allowed")
    remote_allowed = bool(remote == 1 or remote is True or str(remote).lower() == "true")

    base_context = build_context_header(job)

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0

    for sec in sections:
        sec_type = sec["section_type"]
        sec_title = sec["section_title"]
        sec_text = sec["content"]

        sub_chunks = split_long_text(sec_text, max_chars=max_chars, overlap=overlap)
        for part_idx, content in enumerate(sub_chunks):
            content_clean = content.strip()
            if len(content_clean) < 30:
                continue

            part_suffix = f" (Part {part_idx + 1})" if len(sub_chunks) > 1 else ""
            full_text = f"{base_context}\nSection: {sec_title}{part_suffix}\n\n{content_clean}"

            chunk_record: dict[str, Any] = {
                "chunk_id": f"{job_id}_{chunk_idx}",
                "job_id": job_id,
                "title": title,
                "company_name": company,
                "location": location,
                "work_type": work_type,
                "experience_level": exp_level,
                "remote_allowed": remote_allowed,
                "min_salary": job.get("min_salary"),
                "max_salary": job.get("max_salary"),
                "currency": job.get("currency"),
                "pay_period": job.get("pay_period"),
                "job_posting_url": posting_url,
                "application_url": app_url,
                "section_type": sec_type,
                "section_title": sec_title,
                "chunk_index": chunk_idx,
                "text": full_text,
                "content": content_clean,
            }
            chunks.append(chunk_record)
            chunk_idx += 1

    # If the job had a dedicated skills_desc and no requirements chunk was generated, create one
    skills_desc = str(job.get("skills_desc") or "").strip()
    has_req = any(c["section_type"] == "requirements" for c in chunks)
    if skills_desc and not has_req and len(skills_desc) >= 15:
        sub_skills = split_long_text(skills_desc, max_chars=max_chars, overlap=overlap)
        for part_idx, content in enumerate(sub_skills):
            content_clean = content.strip()
            if len(content_clean) < 15:
                continue
            part_suffix = f" (Part {part_idx + 1})" if len(sub_skills) > 1 else ""
            full_text = f"{base_context}\nSection: Skills & Requirements{part_suffix}\n\n{content_clean}"
            chunk_record = {
                "chunk_id": f"{job_id}_{chunk_idx}",
                "job_id": job_id,
                "title": title,
                "company_name": company,
                "location": location,
                "work_type": work_type,
                "experience_level": exp_level,
                "remote_allowed": remote_allowed,
                "min_salary": job.get("min_salary"),
                "max_salary": job.get("max_salary"),
                "currency": job.get("currency"),
                "pay_period": job.get("pay_period"),
                "job_posting_url": posting_url,
                "application_url": app_url,
                "section_type": "requirements",
                "section_title": "Skills & Requirements",
                "chunk_index": chunk_idx,
                "text": full_text,
                "content": content_clean,
            }
            chunks.append(chunk_record)
            chunk_idx += 1

    total = len(chunks)
    for c in chunks:
        c["total_chunks_in_job"] = total

    return chunks


def process_jobs_file(
    input_path: Path,
    output_path: Path,
    max_chars: int = 1600,
    overlap: int = 150,
) -> dict[str, Any]:
    """Process an entire jobs_clean.jsonl file into job_chunks.jsonl."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_jobs = 0
    total_chunks = 0
    section_counts: dict[str, int] = {}
    lengths: list[int] = []

    with open(input_path, "r", encoding="utf-8") as in_f, open(output_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            if not line.strip():
                continue
            total_jobs += 1
            job = json.loads(line)
            chunks = chunk_job(job, max_chars=max_chars, overlap=overlap)
            for chunk in chunks:
                total_chunks += 1
                st = chunk["section_type"]
                section_counts[st] = section_counts.get(st, 0) + 1
                lengths.append(len(chunk["content"]))
                out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    summary = {
        "total_jobs": total_jobs,
        "total_chunks": total_chunks,
        "avg_chunks_per_job": round(total_chunks / max(total_jobs, 1), 2),
        "section_counts": section_counts,
        "content_length_stats": {
            "min": min(lengths) if lengths else 0,
            "median": sorted(lengths)[len(lengths) // 2] if lengths else 0,
            "max": max(lengths) if lengths else 0,
        },
    }
    return summary
