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


def extract_education(text: str) -> list[str]:
    """Extract degree, institution, and GPA lines from resume text."""
    if not text or not text.strip():
        return []

    results: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = re.sub(r"^\s*(?:[-•*▪◦‣]|\d+\.)\s+", "", raw_line).strip()
        line = re.sub(r"^education\s*[:\-–|]\s*", "", line, flags=re.IGNORECASE).strip()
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
