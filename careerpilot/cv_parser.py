"""CV / Resume document parser supporting PDF text extraction, plain text, and Multimodal Vision models."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_EDUCATION_CASE_INSENSITIVE_PATTERNS = (
    r"\b(?:b\.s\.?c?|b\.a\.|m\.s\.?c?|m\.a\.|m\.b\.a\.|ph\.?d\.?|b\.?tech|m\.?tech|mba)(?=\W|$)",
    r"\bbachelor(?:'?s)?\b",
    r"\bmaster(?:'?s\b|\s+(?:of|in|degree|from)\b)",
    r"\bdoctorate\b",
    r"\b(?:university|college|institute\s+of\s+technology|gpa)\b",
)
_EDUCATION_CASE_SENSITIVE_PATTERNS = (
    r"\b(?:BS|BSc|MS|MSc|BA|MA)\b(?=\s+(?:in|of)\b|[,\s\-–|()]|$)",
)
_EDUCATION_REGEX_CI = re.compile("|".join(_EDUCATION_CASE_INSENSITIVE_PATTERNS), re.IGNORECASE)
_EDUCATION_REGEX_CS = re.compile("|".join(_EDUCATION_CASE_SENSITIVE_PATTERNS))

_PAGE_MARKER_RE = re.compile(r"^---\s*Page\s+\d+\s*---$", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-•*▪◦‣]|\d+\.)\s+")
_EDUCATION_HEADING_RE = re.compile(
    r"^(?:education(?:\s*(?:&|and)\s*training)?|academic\s+(?:background|history)|educational\s+background)$",
    re.IGNORECASE,
)
_EDUCATION_INLINE_RE = re.compile(
    r"^education\s*[:\-–|]\s*(.+)$",
    re.IGNORECASE,
)
_OTHER_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:work\s+|professional\s+|relevant\s+|internship\s+|volunteer\s+)?experience|"
    r"employment(?:\s+history)?|(?:work|career)\s+history|"
    r"(?:key\s+|selected\s+|personal\s+|academic\s+|technical\s+|research\s+)?projects|"
    r"(?:technical\s+)?skills|core\s+competencies|competencies|technologies|tech\s+stack|tools|"
    r"(?:professional\s+|executive\s+)?summary|profile|about(?:\s+me)?|(?:career\s+)?objective|"
    r"certifications?|certificates?|licenses?(?:\s*(?:&|and)\s*certifications?)?|training|"
    r"publications?|papers?|research|patents?|"
    r"awards?|honors?(?:\s*(?:&|and)\s*awards?)?|achievements?|accomplishments?|"
    r"(?:extracurricular\s+)?activities|leadership|volunteering|community|"
    r"languages?|interests?|hobbies|references|additional\s+information|other"
    r")$",
    re.IGNORECASE,
)
_OTHER_INLINE_SECTION_RE = re.compile(
    r"^(?:(?:work\s+|professional\s+)?experience|projects|skills|technical\s+skills|"
    r"summary|profile|objective|certifications?|publications?|awards?)\s*[:\-–|]\s*",
    re.IGNORECASE,
)


def _normalize_heading_candidate(line: str) -> str:
    """Strip markdown decoration and trailing punctuation from a potential heading line."""
    cleaned = line.strip()
    cleaned = re.sub(r"^[#*_=\-|\s]+", "", cleaned)
    cleaned = re.sub(r"[#*_=\-|:\s]+$", "", cleaned)
    return cleaned.strip()


def _is_generic_non_edu_heading(raw_line: str, normalized: str) -> bool:
    """Detect standalone markdown, colon-terminated, or ALL-CAPS headings outside education."""
    if not normalized or len(normalized) > 45:
        return False
    if _EDUCATION_REGEX_CI.search(normalized) or _EDUCATION_REGEX_CS.search(normalized):
        return False
    stripped = raw_line.strip()
    if stripped.startswith("#"):
        return True
    if stripped.endswith(":") and ":" not in stripped[:-1]:
        return True
    # Standalone ALL-CAPS heading (e.g. "WORK HISTORY", "KEY PROJECTS") without digits
    return (
        normalized.isupper()
        and any(c.isalpha() for c in normalized)
        and not any(c.isdigit() for c in normalized)
        and len(normalized.split()) <= 5
    )


def extract_education(text: str) -> list[str]:
    """Extract degree, institution, and GPA lines scoped to the Education section."""
    if not text or not text.strip():
        return []

    results: list[str] = []
    seen: set[str] = set()
    current_section: str | None = None
    saw_education_section = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or _PAGE_MARKER_RE.match(stripped):
            continue

        is_bullet = bool(_BULLET_PREFIX_RE.match(raw_line))
        candidate_text = _BULLET_PREFIX_RE.sub("", raw_line).strip()

        if not is_bullet:
            inline_edu = _EDUCATION_INLINE_RE.match(stripped)
            if inline_edu:
                current_section = "education"
                saw_education_section = True
                candidate_text = inline_edu.group(1).strip()
            else:
                norm_heading = _normalize_heading_candidate(stripped)
                if _EDUCATION_HEADING_RE.match(norm_heading):
                    current_section = "education"
                    saw_education_section = True
                    continue
                if _OTHER_SECTION_HEADING_RE.match(norm_heading) or _OTHER_INLINE_SECTION_RE.match(stripped):
                    current_section = "other"
                    continue
                if current_section == "education" and _is_generic_non_edu_heading(raw_line, norm_heading):
                    current_section = "other"
                    continue

        if current_section == "other":
            continue
        if saw_education_section and current_section != "education":
            continue

        line = re.sub(r"^education\s*[:\-–|]\s*", "", candidate_text, flags=re.IGNORECASE).strip()
        if not line:
            continue
        if _EDUCATION_REGEX_CI.search(line) or _EDUCATION_REGEX_CS.search(line):
            norm_key = line.lower()
            if norm_key not in seen:
                seen.add(norm_key)
                results.append(line)
    return results


class CandidateProfile(BaseModel):
    """Structured candidate profile extracted from a CV / resume."""

    candidate_name: str | None = None
    summary: str = ""
    technical_skills: list[str] = Field(
        default_factory=list,
        description="Core languages, libraries, and engineering skills (e.g., Python, Docker, PyTorch)",
    )
    tools_and_frameworks: list[str] = Field(
        default_factory=list,
        description="Supporting tools, cloud providers, and databases (e.g., AWS, PostgreSQL, Git)",
    )
    years_of_experience: float | None = None
    experience_level: str = Field(
        default="Mid-Senior level",
        description="Deduced level: Entry level, Associate, Mid-Senior level, or Director",
    )
    education: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(
        default_factory=list,
        description="Best matching job titles or target roles inferred from candidate history",
    )
    raw_text: str = ""


class CVParser:
    """Extracts text from candidate CVs via PDF reader, plain text, or multimodal vision models."""

    @staticmethod
    def extract_education(text: str) -> list[str]:
        """Extract degree, institution, and GPA lines from resume text."""
        return extract_education(text)

    @staticmethod
    def extract_text_from_pdf(pdf_source: str | Path | bytes | BinaryIO) -> str:
        """Extract text from a PDF file path, raw bytes, or stream using pypdf."""
        try:
            import pypdf
        except ImportError:
            raise RuntimeError(
                "The 'pypdf' package is not installed in the active Python environment. "
                "Activate your project virtual environment (.\\knowledge-base\\.venv\\Scripts\\activate) "
                "or install it with: pip install pypdf"
            )

        try:
            if isinstance(pdf_source, (str, Path)):
                # If pdf_source is already extracted text containing newlines, return directly
                if isinstance(pdf_source, str) and ("\n" in pdf_source or "\r" in pdf_source):
                    return pdf_source.strip()
                reader = pypdf.PdfReader(str(pdf_source))
            elif isinstance(pdf_source, bytes):
                reader = pypdf.PdfReader(io.BytesIO(pdf_source))
            else:
                reader = pypdf.PdfReader(pdf_source)

            # Check if encrypted / password-protected
            if getattr(reader, "is_encrypted", False):
                try:
                    reader.decrypt("")
                except Exception as dec_err:
                    raise RuntimeError("PDF is encrypted/password-protected and cannot be parsed.") from dec_err

            page_texts: list[str] = []
            for i, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                    text = text.strip()
                    if text:
                        page_texts.append(f"--- Page {i + 1} ---\n{text}")
                except (pypdf.errors.PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError, UnicodeError) as page_err:
                    logger.warning("Failed extracting text from page %d: %s", i + 1, page_err)

            extracted = "\n\n".join(page_texts).strip()
            logger.info(
                "Extracted %d characters from PDF across %d pages",
                len(extracted),
                len(reader.pages),
            )
            return extracted
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            raise RuntimeError(f"Error parsing PDF document: {e}") from e

    @classmethod
    def extract_text_from_file(
        cls,
        source: str | Path | bytes,
        filename: str | None = None,
    ) -> str:
        """Extract text from PDF, TXT, Markdown document or raw CV text string."""
        # If source is already a text string containing newlines or raw CV content, return directly
        if isinstance(source, str) and ("\n" in source or "\r" in source):
            return source.strip()

        fname = filename or (str(source) if isinstance(source, (str, Path)) else "")
        fname_lower = fname.lower()

        if fname_lower.endswith(".pdf"):
            if isinstance(source, str):
                try:
                    p = Path(source)
                    if p.is_file():
                        return cls.extract_text_from_pdf(p)
                except OSError:
                    pass
                return source.strip()
            return cls.extract_text_from_pdf(source)

        if isinstance(source, bytes):
            if source.startswith(b"%PDF"):
                return cls.extract_text_from_pdf(source)
            return source.decode("utf-8", errors="replace").strip()

        if isinstance(source, Path):
            if not source.exists():
                raise FileNotFoundError(f"File not found: {source}")
            if source.suffix.lower() == ".pdf":
                return cls.extract_text_from_pdf(source)
            return source.read_text(encoding="utf-8", errors="replace").strip()

        if isinstance(source, str):
            # If string contains newlines or is raw CV content, return directly
            if "\n" in source or "\r" in source:
                return source.strip()
            try:
                path = Path(source)
                if path.exists() and path.is_file():
                    if path.suffix.lower() == ".pdf":
                        return cls.extract_text_from_pdf(path)
                    return path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            return source.strip()

        raise ValueError("Unsupported input format for CV parsing.")

    @classmethod
    def is_scanned_or_sparse(cls, extracted_text: str, min_chars: int = 150) -> bool:
        """Detect if PDF extraction yielded negligible text (scanned PDF or heavy graphic resume)."""
        return len(extracted_text.strip()) < min_chars

    @classmethod
    def parse_with_multimodal(
        cls,
        image_or_pdf_bytes: bytes,
        mime_type: str = "application/pdf",
        prompt: str | None = None,
        llm_client: Any = None,
    ) -> str:
        """Multimodal extraction fallback for scanned CVs, complex multi-column layouts, or image files.

        Accepts document bytes and dispatches to a multimodal vision LLM to transcribe
        and reconstruct the candidate resume layout.
        """
        default_prompt = (
            "You are an expert technical resume parser. Transcribe this candidate CV into clean, "
            "structured markdown text preserving all sections: Summary, Experience, Technical Skills, "
            "Education, and Projects. Ensure multi-column layouts and tables are cleanly linearized."
        )
        query_prompt = prompt or default_prompt

        if llm_client is not None:
            # Dispatch to provided multimodal LLM client (e.g., Google genai / OpenAI vision)
            logger.info("Calling multimodal LLM for CV vision transcription (mime: %s)...", mime_type)
            try:
                response = llm_client.generate_content(
                    contents=[
                        {"mime_type": mime_type, "data": image_or_pdf_bytes},
                        query_prompt,
                    ]
                )
                return getattr(response, "text", str(response)).strip()
            except Exception as e:
                logger.error("Multimodal model call failed: %s", e)
                raise

        # When running in mock or client-free mode, return notice
        return f"[Multimodal Vision Mode Ready]: Attach multimodal LLM client to parse {mime_type} ({len(image_or_pdf_bytes)} bytes)."
