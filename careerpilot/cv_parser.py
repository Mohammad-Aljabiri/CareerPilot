"""CV / Resume document parser supporting PDF text extraction, plain text, and LLM structured extraction."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from pydantic import BaseModel, Field, ValidationError, field_validator

if TYPE_CHECKING:
    from careerpilot.gemini_synthesizer import GeminiSynthesizer

logger = logging.getLogger(__name__)


def strip_page_markers(text: str) -> str:
    """Remove '--- Page N ---' markers emitted by extract_text_from_pdf without regex."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("--- Page ") and stripped.endswith("---"):
            continue
        cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines).strip()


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
        description="Deduced level: Internship, Entry level, Associate, Mid-Senior level, Director, or Executive",
    )
    education: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(
        default_factory=list,
        description="Best matching job titles or target roles inferred from candidate history",
    )
    raw_text: str = ""


class _LLMProfilePayload(BaseModel):
    """Validated JSON structure returned by Gemini for CV extraction."""

    candidate_name: str | None = None
    summary: str = ""
    technical_skills: list[str] = Field(default_factory=list)
    tools_and_frameworks: list[str] = Field(default_factory=list)
    years_of_experience: float | None = None
    experience_level: str = "Entry level"
    education: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)

    @field_validator(
        "technical_skills",
        "tools_and_frameworks",
        "education",
        "target_roles",
        mode="before",
    )
    @classmethod
    def _clean_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("candidate_name", mode="before")
    @classmethod
    def _clean_name(cls, value: Any) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @field_validator("summary", mode="before")
    @classmethod
    def _clean_summary(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class CVParser:
    """Extracts text and structured candidate profiles from CVs via PDF reader, plain text, or LLM."""

    @staticmethod
    def _build_profile_prompt(cv_text: str) -> str:
        return (
            "You are a precise technical resume parser. Extract a structured candidate profile "
            "from the FULL resume below as a single JSON object with these exact keys:\n"
            "{\n"
            '  "candidate_name": string | null,\n'
            '  "summary": string (1-2 concise sentences summarizing the candidate),\n'
            '  "technical_skills": [string] (programming languages, ML/AI, web frameworks, core engineering skills),\n'
            '  "tools_and_frameworks": [string] (cloud, DevOps, containers, databases, CI/CD, Git, Linux, vector DBs),\n'
            '  "years_of_experience": number | null,\n'
            '  "experience_level": "Internship" | "Entry level" | "Associate" | "Mid-Senior level" | "Director" | "Executive",\n'
            '  "education": [string] (degrees, institutions, minors, and GPAs from the Education section ONLY),\n'
            '  "target_roles": [string] (canonical job titles matching the candidate; preserve acronyms like AI, ML, NLP, SRE, QA, UI/UX, DevOps)\n'
            "}\n\n"
            "Rules:\n"
            "- Read the ENTIRE resume including skills, projects, and education near the end.\n"
            "- Only include skills, degrees, and roles explicitly supported by the resume text.\n"
            "- Do NOT treat job/project descriptions that mention universities or students as Education entries.\n"
            "- Use canonical skill names where obvious (e.g., 'Kubernetes', 'PostgreSQL', 'Scikit-Learn', 'FastAPI', 'PyTorch', 'Next.js', 'Node.js').\n"
            "- Ignore everyday English words like 'go ahead' or 'go-to-market' — only include 'Go' if it refers to the Go/Golang language.\n"
            "- Return JSON ONLY.\n\n"
            f"--- FULL RESUME ---\n{cv_text}\n--- END RESUME ---"
        )

    @classmethod
    def extract_profile_with_llm(
        cls,
        text: str,
        synthesizer: GeminiSynthesizer | None = None,
        filename: str | None = None,
    ) -> CandidateProfile | None:
        """Extract a full CandidateProfile using Gemini structured JSON output (no text truncation)."""
        if not text or not text.strip():
            return None

        if synthesizer is None:
            from careerpilot.gemini_synthesizer import GeminiSynthesizer

            synth = GeminiSynthesizer()
        else:
            synth = synthesizer

        if not synth.is_configured:
            return None

        cleaned_text = strip_page_markers(text)
        raw_json = synth.generate_json(
            cls._build_profile_prompt(cleaned_text),
            temperature=0.0,
            max_output_tokens=4096,
        )
        if not isinstance(raw_json, str) or not raw_json.strip():
            return None

        try:
            parsed = _LLMProfilePayload.model_validate_json(raw_json)
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning("Invalid CandidateProfile JSON from Gemini (%s); skipping LLM profile.", exc)
            return None

        candidate_name = parsed.candidate_name
        if not candidate_name and filename:
            stem = Path(filename).stem.replace("_", " ").replace("-", " ")
            parts = [p for p in stem.split() if p.lower() not in {"resume", "cv"}]
            if parts:
                candidate_name = " ".join(parts).title()

        summary = parsed.summary or (" ".join(cleaned_text.split())[:300].strip())
        return CandidateProfile(
            candidate_name=candidate_name,
            summary=summary,
            technical_skills=sorted(dict.fromkeys(parsed.technical_skills)),
            tools_and_frameworks=sorted(dict.fromkeys(parsed.tools_and_frameworks)),
            years_of_experience=parsed.years_of_experience,
            experience_level=parsed.experience_level,
            education=parsed.education,
            target_roles=parsed.target_roles,
            raw_text=text,
        )

    @classmethod
    def extract_education(
        cls,
        text: str,
        synthesizer: GeminiSynthesizer | None = None,
    ) -> list[str]:
        """Extract education lines via LLM structured output, or [] when offline/unavailable."""
        profile = cls.extract_profile_with_llm(text, synthesizer=synthesizer)
        return profile.education if profile is not None else []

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
                if isinstance(pdf_source, str) and ("\n" in pdf_source or "\r" in pdf_source):
                    return pdf_source.strip()
                reader = pypdf.PdfReader(str(pdf_source))
            elif isinstance(pdf_source, bytes):
                reader = pypdf.PdfReader(io.BytesIO(pdf_source))
            else:
                reader = pypdf.PdfReader(pdf_source)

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
        """Multimodal extraction fallback for scanned CVs, complex multi-column layouts, or image files."""
        default_prompt = (
            "You are an expert technical resume parser. Transcribe this candidate CV into clean, "
            "structured markdown text preserving all sections: Summary, Experience, Technical Skills, "
            "Education, and Projects. Ensure multi-column layouts and tables are cleanly linearized."
        )
        query_prompt = prompt or default_prompt

        if llm_client is not None:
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

        return f"[Multimodal Vision Mode Ready]: Attach multimodal LLM client to parse {mime_type} ({len(image_or_pdf_bytes)} bytes)."
