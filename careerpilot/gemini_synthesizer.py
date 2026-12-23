"""Gemini LLM synthesizer for grounded RAG query responses.

Synthesizes answers grounded strictly in retrieved job posting citations using
Google Gemini API (via direct REST / HTTPX), with auto-discovery of active models
and offline extractive fallback.
"""

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from typing import Any

import httpx

from careerpilot.config import get_settings
from careerpilot.retriever import SourceCitation

logger = logging.getLogger(__name__)


class GeminiSynthesizer:
    """Synthesizes structured career advice and requirement summaries using Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        if api_key is not None:
            self.api_key = api_key
        else:
            self.api_key = settings.gemini_api_key
        raw_model = model_name or settings.gemini_model or "gemini-3.8-flash"
        if raw_model and not raw_model.startswith("gemini-"):
            raw_model = f"gemini-{raw_model}"
        self.model_name = raw_model
        self._http_client = http_client
        self._cached_endpoint: str | None = None
        self._cached_model: str | None = None

    @property
    def is_configured(self) -> bool:
        """Check if a Gemini API key is configured."""
        return bool(self.api_key and self.api_key.strip())

    def _execute_gemini_call(
        self,
        client: httpx.Client,
        payload: dict[str, Any],
    ) -> tuple[int, dict[str, Any] | str]:
        """Execute Gemini request with automatic version and model fallback."""
        candidates: list[str] = []
        if self.model_name:
            candidates.append(self.model_name)
        for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"):
            if m not in candidates:
                candidates.append(m)

        versions = ("v1beta", "v1")
        last_error_code = 500
        last_error_text = ""

        # 1. Try cached endpoint & model if already discovered
        if self._cached_endpoint and self._cached_model:
            cached_url = f"https://generativelanguage.googleapis.com/{self._cached_endpoint}/models/{self._cached_model}:generateContent?key={self.api_key}"
            try:
                r = client.post(cached_url, json=payload)
                if r.status_code == 200:
                    return 200, r.json()
            except (httpx.HTTPError, ValueError):
                self._cached_endpoint = None
                self._cached_model = None

        # 2. Try auto-discovery via ListModels to find active models supported by this key
        for ver in versions:
            try:
                list_url = f"https://generativelanguage.googleapis.com/{ver}/models?key={self.api_key}"
                probe = client.get(list_url, timeout=6.0)
                if probe.status_code == 200:
                    models_data = probe.json().get("models", [])
                    available = [
                        m["name"].replace("models/", "")
                        for m in models_data
                        if "generateContent" in m.get("supportedGenerationMethods", [])
                    ]
                    # Check candidates in available list
                    for cand in candidates:
                        if cand in available:
                            call_url = f"https://generativelanguage.googleapis.com/{ver}/models/{cand}:generateContent?key={self.api_key}"
                            call_res = client.post(call_url, json=payload)
                            if call_res.status_code == 200:
                                self._cached_endpoint = ver
                                self._cached_model = cand
                                logger.info("Using Gemini model '%s' on API '%s'", cand, ver)
                                return 200, call_res.json()
                    # If candidates not found, pick first available flash model
                    if available:
                        flash_avail = [m for m in available if "flash" in m]
                        best = flash_avail[0] if flash_avail else available[0]
                        call_url = f"https://generativelanguage.googleapis.com/{ver}/models/{best}:generateContent?key={self.api_key}"
                        call_res = client.post(call_url, json=payload)
                        if call_res.status_code == 200:
                            self._cached_endpoint = ver
                            self._cached_model = best
                            logger.info("Auto-selected Gemini model '%s' on API '%s'", best, ver)
                            return 200, call_res.json()
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                logger.debug("ListModels discovery probe on %s failed: %s", ver, e)

        # 3. Fallback to direct candidate attempts
        for ver in versions:
            for cand in candidates:
                trial_url = f"https://generativelanguage.googleapis.com/{ver}/models/{cand}:generateContent?key={self.api_key}"
                try:
                    res = client.post(trial_url, json=payload)
                    if res.status_code == 200:
                        self._cached_endpoint = ver
                        self._cached_model = cand
                        return 200, res.json()
                    last_error_code = res.status_code
                    last_error_text = res.text
                except (httpx.HTTPError, ValueError) as ex:
                    last_error_text = str(ex)

        return last_error_code, last_error_text

    def extract_offline_summary(
        self,
        query: str,
        citations: list[SourceCitation],
        warning_message: str | None = None,
    ) -> str:
        """Format retrieved postings into a plain snippet summary without LLM or regex extraction."""
        if not citations:
            return "No matching job postings found in the knowledge base."

        notice = warning_message or (
            "⚠️ **Gemini API Key Not Configured**\n"
            "Running in offline mode (hybrid search + reranker; inferred filters and AI synthesis disabled). "
            "Add `GEMINI_API_KEY=your_key` to your `.env` file to enable online tool calling and synthesis."
        )

        lines: list[str] = []
        if notice:
            lines.extend([notice, ""])

        lines.append(
            f"**Takeaway:** Retrieved {len(citations)} matching postings for *\"{query}\"* "
            "via offline hybrid search and reranking."
        )
        lines.append("")

        for idx, cite in enumerate(citations[:5], start=1):
            sec = cite.section_title or (cite.section_type.capitalize() if cite.section_type else "General")
            snippet = cite.content.strip().replace("\n", " ")
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            lines.append(f"• **{cite.title}** ({cite.company_name}) [{sec}]: {snippet} [{idx}]")

        return "\n".join(lines)

    def transcribe_pdf_multimodal(self, pdf_bytes: bytes) -> str:
        """Transcribe a scanned or complex PDF resume into text using Gemini Multimodal Vision."""
        if not self.is_configured:
            return ""

        import base64

        b64_data = base64.b64encode(pdf_bytes).decode("utf-8")
        prompt = (
            "You are an expert technical resume parser. Transcribe this candidate CV into clean, "
            "structured markdown text preserving all sections: Summary, Experience, Technical Skills, "
            "Education, and Projects. Extract all text accurately without commentary."
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "application/pdf",
                                "data": b64_data,
                            }
                        },
                        {"text": prompt},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 2048,
            },
        }

        try:
            client_cm = (
                nullcontext(self._http_client)
                if self._http_client is not None
                else httpx.Client(timeout=30.0)
            )
            with client_cm as client:
                status_code, data = self._execute_gemini_call(client, payload)
            if status_code == 200 and isinstance(data, dict):
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"].strip()
            logger.warning("Gemini multimodal transcription failed (status %d)", status_code)
        except (httpx.HTTPError, ValueError, OSError, KeyError, IndexError, TypeError) as e:
            logger.warning("Failed calling Gemini multimodal vision for PDF: %s", e)
        return ""

    def _client_context(self, timeout: float = 25.0) -> Any:
        """Return injected HTTP client context or create a managed httpx.Client."""
        return (
            nullcontext(self._http_client)
            if self._http_client is not None
            else httpx.Client(timeout=timeout)
        )

    @staticmethod
    def _extract_finish_reason(data: Any) -> str | None:
        """Extract finishReason from the first Gemini candidate if present."""
        if not isinstance(data, dict):
            return None
        candidates = data.get("candidates", [])
        if not candidates or not isinstance(candidates[0], dict):
            return None
        reason = candidates[0].get("finishReason")
        return str(reason) if reason is not None else None

    @staticmethod
    def _extract_candidate_text(data: Any) -> str | None:
        """Extract text from the first candidate in a Gemini response payload."""
        if not isinstance(data, dict):
            return None
        candidates = data.get("candidates", [])
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts and isinstance(parts[0], dict) and "text" in parts[0]:
            return str(parts[0]["text"]).strip()
        return None

    @staticmethod
    def _strip_json_fences(raw_text: str) -> str:
        """Strip optional markdown code fences surrounding JSON output."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    @staticmethod
    def _extract_function_calls(data: Any) -> list[dict[str, Any]]:
        """Extract Gemini functionCall entries from the first candidate response."""
        if not isinstance(data, dict):
            return []
        candidates = data.get("candidates", [])
        if not candidates:
            return []
        parts = candidates[0].get("content", {}).get("parts", [])
        calls: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            fc = part.get("functionCall")
            if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"].strip():
                raw_args = fc.get("args")
                calls.append(
                    {
                        "name": fc["name"].strip(),
                        "args": raw_args if isinstance(raw_args, dict) else {},
                    }
                )
        return calls

    def call_with_tools(
        self,
        prompt: str,
        tool_declarations: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout: float | None = None,
        mode: str = "ANY",
    ) -> dict[str, Any] | None:
        """Call Gemini with native function declarations, returning None if unconfigured or on failure."""
        if not self.is_configured:
            return None

        effective_timeout = timeout if timeout is not None else get_settings().llm_tool_timeout_s
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": tool_declarations}],
            "toolConfig": {"functionCallingConfig": {"mode": mode}},
            "generationConfig": {
                "temperature": temperature,
            },
        }

        try:
            with self._client_context(timeout=effective_timeout) as client:
                status_code, data = self._execute_gemini_call(client, payload)
            if status_code == 200:
                function_calls = self._extract_function_calls(data)
                raw_text = self._extract_candidate_text(data)
                return {
                    "function_calls": function_calls,
                    "raw_text": raw_text,
                }
            logger.warning("Gemini tool-calling request failed (status %d)", status_code)
        except (httpx.HTTPError, ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Failed calling Gemini with tools: %s", exc)
        return None

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
    ) -> str | None:
        """Call Gemini for JSON-only output, returning None if unconfigured or on failure."""
        if not self.is_configured:
            return None

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
        }

        try:
            with self._client_context(timeout=8.0) as client:
                status_code, data = self._execute_gemini_call(client, payload)
            if status_code == 200:
                finish_reason = self._extract_finish_reason(data)
                if finish_reason == "MAX_TOKENS":
                    usage = data.get("usageMetadata", {}) if isinstance(data, dict) else {}
                    logger.warning(
                        "Gemini JSON output truncated (finishReason=MAX_TOKENS, max_output_tokens=%d, usage=%s).",
                        max_output_tokens,
                        usage,
                    )
                    return None
                text = self._extract_candidate_text(data)
                if text:
                    return self._strip_json_fences(text)
                logger.warning(
                    "Gemini JSON call returned empty or unparseable candidates (finishReason=%s): %s",
                    finish_reason,
                    data,
                )
                return None
            logger.warning("Gemini JSON call failed (status %d)", status_code)
        except (httpx.HTTPError, ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Failed calling Gemini for JSON output: %s", exc)
        return None

    def synthesize_response(
        self,
        query: str,
        grounded_context: str,
        citations: list[SourceCitation],
    ) -> str:
        """Synthesize a grounded answer using Gemini LLM, or fallback to offline extraction."""
        if not self.is_configured:
            logger.info("Gemini API key not configured. Using offline extraction.")
            return self.extract_offline_summary(query, citations)

        prompt = (
            "You are CareerPilot, a focused career intelligence engine analyzing verified LinkedIn job postings.\n"
            f"The candidate asked: \"{query}\"\n\n"
            f"--- Job Postings Context ---\n{grounded_context}\n----------------------------\n\n"
            "Format Instructions (STRICT):\n"
            "1. First line: A concise, bold one-line takeaway answering the question directly (e.g., '**Takeaway:** Employers primarily demand...').\n"
            "2. Follow with 3 to 5 concise bullet points (max ~150 words total) detailing core technical skills, required frameworks, education, and key responsibilities.\n"
            "3. Ground every statement strictly in the provided excerpts and cite sources with [1], [2], etc. "
            "Format adjacent citations directly next to each other as [1][2] with no commas or spaces between brackets (e.g., '...systems [1][2].', never '[1], [2].' or '[1, 2].').\n"
            "4. No conversational filler, greetings, or pleasantries (do NOT say 'Hello!', 'As CareerPilot...', etc.). Begin directly with the takeaway and bullets."
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 4096,
            },
        }

        try:
            client_cm = (
                nullcontext(self._http_client)
                if self._http_client is not None
                else httpx.Client(timeout=25.0)
            )
            with client_cm as client:
                status_code, data = self._execute_gemini_call(client, payload)

            if status_code == 200 and isinstance(data, dict):
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"].strip()

                logger.warning("Gemini returned unexpected response structure: %s", data)
                return self.extract_offline_summary(
                    query,
                    citations,
                    warning_message="⚠️ **Gemini response was empty or unparseable.** Showing extracted requirements:",
                )

            err_detail = str(data)[:140] if data else "Unknown error"
            logger.error("Gemini API error (%d): %s", status_code, err_detail)
            return self.extract_offline_summary(
                query,
                citations,
                warning_message=(
                    f"⚠️ **Gemini API Error (Status {status_code})**: {err_detail}...\n"
                    "Showing extracted requirements from retrieved postings:"
                ),
            )
        except (httpx.HTTPError, ValueError, OSError, KeyError, IndexError, TypeError) as e:
            logger.exception("Failed to connect to Gemini API")
            return self.extract_offline_summary(
                query,
                citations,
                warning_message=(
                    f"⚠️ **Gemini Connection Error**: {e}\n"
                    "Showing extracted requirements from retrieved postings:"
                ),
            )
