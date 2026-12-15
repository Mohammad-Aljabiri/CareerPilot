"""Cross-encoder reranking service for CareerPilot using BAAI/bge-reranker-v2-m3."""

from __future__ import annotations

import logging
from typing import Any

from qdrant_client import models

logger = logging.getLogger(__name__)


def build_candidate_passage(chunk: dict[str, Any] | models.ScoredPoint) -> str:
    """Build a rich passage string from a chunk dict or Qdrant ScoredPoint.

    Enriches the content with Job Title, Company, and Section headers so short
    or bulleted excerpts retain complete context during cross-encoder scoring.
    """
    if isinstance(chunk, models.ScoredPoint):
        payload = chunk.payload or {}
    elif isinstance(chunk, dict):
        payload = chunk.get("payload", chunk)
    else:
        payload = getattr(chunk, "payload", {})

    title = payload.get("title", "")
    company = payload.get("company_name", "")
    section = payload.get("section_title") or payload.get("section_type", "General")
    content = payload.get("content") or payload.get("text", "")

    header_parts: list[str] = []
    if title:
        if company:
            header_parts.append(f"Job: {title} at {company}")
        else:
            header_parts.append(f"Job: {title}")
    if section:
        header_parts.append(f"Section: {section.capitalize()}")

    if header_parts:
        header_str = " | ".join(header_parts)
        return f"{header_str}\n{content}".strip()
    return content.strip()


class BGEReranker:
    """Wrapper around FlagEmbedding's FlagReranker for fine-grained semantic reranking."""

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool | None = None,
        device: str | None = None,
        max_length: int = 384,
    ) -> None:
        import os

        import torch
        from FlagEmbedding import FlagReranker

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.device == "cpu":
            threads = min(os.cpu_count() or 8, 8)
            torch.set_num_threads(threads)

        if use_fp16 is None:
            if "cuda" in self.device and torch.cuda.is_available():
                if ":" in self.device:
                    dev_idx = int(self.device.split(":", 1)[1])
                    major, _ = torch.cuda.get_device_capability(dev_idx)
                else:
                    major, _ = torch.cuda.get_device_capability()
                self.use_fp16 = major >= 8
            else:
                self.use_fp16 = False
        else:
            self.use_fp16 = use_fp16

        self.max_length = max_length
        self.model_name = model_name_or_path

        logger.info(
            "Initializing FlagReranker ('%s') on device='%s', use_fp16=%s, max_length=%d",
            self.model_name,
            self.device,
            self.use_fp16,
            self.max_length,
        )
        devices_arg = [self.device] if "cuda" in self.device else None
        self.model = FlagReranker(
            model_name_or_path=self.model_name,
            use_fp16=self.use_fp16,
            devices=devices_arg,
        )

        # Ensure model is permanently on device and in target dtype to prevent per-call reloads
        if hasattr(self.model, "model") and self.model.model is not None:
            self.model.model.to(self.device)
            if self.use_fp16:
                self.model.model.half()
            self.model.model.eval()

        self.dtype = (
            str(next(self.model.model.parameters()).dtype)
            if hasattr(self.model, "model") and self.model.model is not None
            else ("float16" if self.use_fp16 else "float32")
        )
        logger.info("BGEReranker ready on device=%s, dtype=%s, max_length=%d", self.device, self.dtype, self.max_length)

    def compute_scores(
        self,
        pairs: list[list[str]] | list[tuple[str, str]],
        batch_size: int = 32,
        max_length: int | None = None,
    ) -> list[float]:
        """Compute relevance logit scores for a list of [query, passage] pairs with direct GPU inference.

        Returns:
            list[float]: Fine-grained relevance scores (higher indicates greater relevance).
        """
        if not pairs:
            return []

        import torch

        effective_max_length = max_length or self.max_length
        num_pairs = len(pairs)
        logger.debug(
            "Reranking %d pairs (device=%s, dtype=%s, max_length=%d, batch_size=%d)",
            num_pairs,
            self.device,
            self.dtype,
            effective_max_length,
            batch_size,
        )

        # Fast direct forward pass avoiding redundant dummy batch adjustment in FlagEmbedding
        if hasattr(self.model, "model") and hasattr(self.model, "tokenizer"):
            all_scores: list[float] = []
            with torch.inference_mode():
                for start_idx in range(0, num_pairs, batch_size):
                    batch = pairs[start_idx : start_idx + batch_size]
                    queries = [p[0] for p in batch]
                    passages = [p[1] for p in batch]
                    encoded = self.model.tokenizer(
                        queries,
                        passages,
                        padding=True,
                        truncation=True,
                        max_length=effective_max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    logits = self.model.model(**encoded).logits.view(-1).float()
                    all_scores.extend(logits.cpu().tolist())
            return all_scores

        scores = self.model.compute_score(
            pairs,
            batch_size=batch_size,
            max_length=effective_max_length,
        )

        if isinstance(scores, float):
            return [scores]
        if hasattr(scores, "tolist"):
            return scores.tolist()
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidate_chunks: list[dict[str, Any] | models.ScoredPoint],
        top_k: int = 5,
        min_score: float | None = None,
        max_chunks_per_job: int = 1,
    ) -> list[dict[str, Any]]:
        """Rerank candidate chunks using the cross-encoder model with document diversity.

        Args:
            query: The user search query.
            candidate_chunks: Candidate points from hybrid search.
            top_k: Maximum number of reranked results to return.
            min_score: Optional minimum relevance score threshold.
            max_chunks_per_job: Max chunks allowed from the same job posting (prevents one job dominating).

        Returns:
            list[dict[str, Any]]: Ordered list of chunk dictionaries with attached `rerank_score`.
        """
        if not candidate_chunks:
            return []

        # Convert each candidate into a normalized dict with enriched text
        normalized_candidates: list[dict[str, Any]] = []
        passages: list[str] = []

        for item in candidate_chunks:
            if isinstance(item, models.ScoredPoint):
                payload = dict(item.payload or {})
                item_dict = {
                    "id": str(item.id),
                    "hybrid_score": float(item.score) if item.score is not None else 0.0,
                    **payload,
                }
            elif isinstance(item, dict):
                item_dict = dict(item)
                if "hybrid_score" not in item_dict:
                    item_dict["hybrid_score"] = float(item_dict.get("score", 0.0))
            else:
                item_dict = {"content": str(item)}

            passage = build_candidate_passage(item)
            passages.append(passage)
            normalized_candidates.append(item_dict)

        # Build pair inputs
        pairs = [[query, passage] for passage in passages]
        scores = self.compute_scores(pairs)

        # Attach scores
        scored_candidates: list[dict[str, Any]] = []
        for candidate, score in zip(normalized_candidates, scores):
            candidate_copy = dict(candidate)
            candidate_copy["rerank_score"] = float(score)
            scored_candidates.append(candidate_copy)

        # Sort descending by rerank_score
        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Filter by min_score if specified
        if min_score is not None:
            scored_candidates = [c for c in scored_candidates if c["rerank_score"] >= min_score]

        if not max_chunks_per_job or max_chunks_per_job <= 0:
            return scored_candidates[:top_k]

        # Enforce diversity across distinct job_ids
        selected: list[dict[str, Any]] = []
        job_counts: dict[str, int] = {}

        # Primary pass: prioritize diversity up to max_chunks_per_job
        for candidate in scored_candidates:
            job_id = str(candidate.get("job_id") or candidate.get("id", ""))
            count = job_counts.get(job_id, 0)
            if count < max_chunks_per_job:
                selected.append(candidate)
                job_counts[job_id] = count + 1
                if len(selected) >= top_k:
                    break

        # Fallback pass: if not enough distinct jobs to fill top_k, fill with next best chunks
        if len(selected) < top_k and len(scored_candidates) > len(selected):
            selected_chunk_ids = {
                str(c.get("chunk_id") or c.get("id")) for c in selected
            }
            for candidate in scored_candidates:
                cid = str(candidate.get("chunk_id") or candidate.get("id"))
                if cid not in selected_chunk_ids:
                    selected.append(candidate)
                    selected_chunk_ids.add(cid)
                    if len(selected) >= top_k:
                        break

        return selected
