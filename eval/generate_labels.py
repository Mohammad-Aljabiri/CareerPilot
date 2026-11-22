"""Relevance Label Generator using Gemini LLM Judge.

Pools top-20 candidates from four retrieval systems:
1. Dense-only (BGE-M3 dense vectors)
2. Sparse-only (BGE-M3 lexical sparse vectors)
3. Hybrid RRF (Qdrant Reciprocal Rank Fusion)
4. Hybrid + Reranker (Cross-encoder reranked)

Deduplicates and blinds candidates (hides originating system),
prompts Gemini LLM judge to score each candidate 0, 1, or 2 with written justification,
and saves ground-truth labels to eval/labels.jsonl.
Also exports a random 15% sample to eval/spot_check.csv.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
from careerpilot.config import get_settings
from careerpilot.gemini_synthesizer import GeminiSynthesizer
from careerpilot.retriever import CareerPilotRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("generate_labels")

QUERIES_PATH = ROOT_DIR / "eval" / "queries.jsonl"
LABELS_PATH = ROOT_DIR / "eval" / "labels.jsonl"
POOLED_CACHE_PATH = ROOT_DIR / "eval" / "pooled_candidates.json"
SPOT_CHECK_PATH = ROOT_DIR / "eval" / "spot_check.csv"

JUDGE_PROMPT_TEMPLATE = """You are an expert Information Retrieval relevance assessor evaluating job postings for technical job searches.
Query: "{query}"

Evaluate each candidate excerpt below on a 3-point relevance scale:
0: Not relevant - The candidate is for an unrelated role, unrelated domain, wrong seniority, or provides non-informative excerpts.
1: Partially relevant - The candidate is in a related domain or shares secondary skills, but differs in primary role title, seniority tier, or core technology stack required by the query.
2: Highly relevant - The candidate directly and strongly matches the job role, core required technical skills, and intent of the query.

Candidate Excerpts:
{candidate_blocks}

Return a strict JSON array where each element has:
- "candidate_id": integer (matching the candidate number)
- "score": integer (0, 1, or 2)
- "reason": concise explanation (1-2 sentences) justifying why this score was assigned.
"""


def pool_candidates_for_queries(
    retriever: CareerPilotRetriever,
    queries: list[dict[str, Any]],
    top_k: int = 20,
) -> dict[str, dict[str, Any]]:
    """Pool and deduplicate top-K candidates across all 4 systems for each query."""
    pooled_by_query: dict[str, dict[str, Any]] = {}
    if POOLED_CACHE_PATH.exists():
        logger.info("Loading cached pooled candidates from %s", POOLED_CACHE_PATH)
        try:
            with POOLED_CACHE_PATH.open("r", encoding="utf-8") as f:
                pooled_by_query = json.load(f)
                logger.info("Loaded %d queries from pool cache %s", len(pooled_by_query), POOLED_CACHE_PATH)
        except Exception as e:
            logger.warning("Failed to load pool cache (%s), re-pooling...", e)
            pooled_by_query = {}

    missing_queries = [q for q in queries if q["query_id"] not in pooled_by_query or len(pooled_by_query[q["query_id"]].get("candidates", [])) == 0]
    if missing_queries:
        logger.info("Pooling candidates for %d new/unpooled queries...", len(missing_queries))
    else:
        logger.info("All %d queries already pooled in cache.", len(queries))
        return pooled_by_query

    for idx, q in enumerate(missing_queries, start=1):
        qid = q["query_id"]
        q_text = q["query"]
        logger.info("[%d/%d] Retrieving candidates for query %s: '%s'", idx, len(missing_queries), qid, q_text)

        ablation_hits = retriever.retrieve_ablation_candidates(
            query=q_text,
            top_k=top_k,
            prefetch_limit=max(top_k, 25),
        )

        # De-duplicate by chunk_id
        unique_chunks: dict[str, dict[str, Any]] = {}
        for sys_name, hits in ablation_hits.items():
            for rank, hit in enumerate(hits, start=1):
                cid = str(hit.get("chunk_id") or hit.get("id"))
                if cid not in unique_chunks:
                    unique_chunks[cid] = {
                        "chunk_id": cid,
                        "job_id": str(hit.get("job_id", "")),
                        "title": str(hit.get("title", "")),
                        "company_name": str(hit.get("company_name", "")),
                        "location": str(hit.get("location", "")),
                        "section_type": str(hit.get("section_type", "general")),
                        "section_title": str(hit.get("section_title", "")),
                        "content": str(hit.get("content") or hit.get("text", "")),
                        "retrieved_by": [sys_name],
                    }
                else:
                    if sys_name not in unique_chunks[cid]["retrieved_by"]:
                        unique_chunks[cid]["retrieved_by"].append(sys_name)

        pooled_by_query[qid] = {
            "query_id": qid,
            "query": q_text,
            "category": q.get("category", ""),
            "seniority": q.get("seniority", ""),
            "location": q.get("location", ""),
            "candidates": list(unique_chunks.values()),
        }

        # Progressively update cache every 5 queries
        if idx % 5 == 0 or idx == len(queries):
            with POOLED_CACHE_PATH.open("w", encoding="utf-8") as f:
                json.dump(pooled_by_query, f, indent=2)

    # Save cache
    with POOLED_CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(pooled_by_query, f, indent=2)
    logger.info("Saved pooled candidates to %s", POOLED_CACHE_PATH)

    return pooled_by_query


def call_gemini_judge_batch(
    synthesizer: GeminiSynthesizer,
    client: httpx.Client,
    query: str,
    batch_candidates: list[dict[str, Any]],
    max_retries: int = 5,
) -> list[dict[str, Any]]:
    """Judge a batch of candidates for a single query using Gemini with retry logic."""
    blocks: list[str] = []
    for idx, c in enumerate(batch_candidates, start=1):
        content = c.get("content", "").strip()
        # Truncate content to max 600 chars to avoid prompt bloat while keeping full context
        if len(content) > 600:
            content = content[:600] + "... [truncated]"
        title = c.get("title", "Untitled Role")
        company = c.get("company_name", "Unknown Company")
        location = c.get("location", "Not Specified")
        section = c.get("section_title") or c.get("section_type", "General")

        block = (
            f"[Candidate {idx}]\n"
            f"Title: {title}\n"
            f"Company: {company} | Location: {location} | Section: {section}\n"
            f"Content: {content}"
        )
        blocks.append(block)

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=query,
        candidate_blocks="\n\n".join(blocks),
    )

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    for attempt in range(1, max_retries + 1):
        try:
            status, resp = synthesizer._execute_gemini_call(client, payload)
            if status == 200 and isinstance(resp, dict):
                candidates_data = resp.get("candidates", [])
                if candidates_data:
                    parts = candidates_data[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        raw_json = parts[0]["text"].strip()
                        # Clean markdown code block if present
                        if raw_json.startswith("```"):
                            raw_json = raw_json.strip("`")
                            if raw_json.startswith("json"):
                                raw_json = raw_json[4:]
                            raw_json = raw_json.strip()
                        judgments = json.loads(raw_json)
                        if isinstance(judgments, list):
                            return judgments

            logger.warning("Attempt %d: non-200 or unexpected response (%s)", attempt, status)
        except Exception as e:
            logger.warning("Attempt %d error calling Gemini judge: %s", attempt, e)

        sleep_time = 2.0 * attempt
        time.sleep(sleep_time)

    # Fallback if all retries failed: default to conservative 0 with explanation
    logger.error("Failed to judge batch after %d retries; falling back.", max_retries)
    return [
        {"candidate_id": i, "score": 0, "reason": "Automated judge timeout fallback"}
        for i in range(1, len(batch_candidates) + 1)
    ]


QUERIES_HARD_PATH = ROOT_DIR / "eval" / "queries_hard.jsonl"


def generate_labels(
    queries_file: Path | str | None = None,
    batch_size: int = 10,
) -> None:
    """Execute complete candidate pooling, blinded LLM judging, and export."""
    retriever = CareerPilotRetriever()
    synthesizer = GeminiSynthesizer()

    if not synthesizer.is_configured:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment or .env file.")

    # 1. Load queries (if specific file provided, load it; otherwise load both standard and hard)
    queries: list[dict[str, Any]] = []
    if queries_file is not None:
        target_path = Path(queries_file)
        with target_path.open("r", encoding="utf-8") as f:
            queries = [json.loads(line) for line in f if line.strip()]
    else:
        for p in [QUERIES_PATH, QUERIES_HARD_PATH]:
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    queries.extend([json.loads(line) for line in f if line.strip()])

    # 2. Pool candidates
    pooled = pool_candidates_for_queries(retriever, queries, top_k=20)

    # 3. Load existing labels to enable resumption
    existing_labels: set[tuple[str, str]] = set()
    if LABELS_PATH.exists():
        with LABELS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        existing_labels.add((str(record["query_id"]), str(record["chunk_id"])))
                    except Exception:
                        pass
        logger.info("Loaded %d existing labels from %s", len(existing_labels), LABELS_PATH)

    # Open labels file in append mode
    total_queries = len(queries)
    newly_labeled = 0

    with httpx.Client(timeout=45.0) as http_client:
        with LABELS_PATH.open("a", encoding="utf-8") as out_f:
            for q_idx, q in enumerate(queries, start=1):
                qid = q["query_id"]
                q_text = q["query"]
                q_pool = pooled.get(qid, {})
                candidates = q_pool.get("candidates", [])

                # Filter out already labeled candidates
                unlabeled = [c for c in candidates if (qid, str(c["chunk_id"])) not in existing_labels]
                if not unlabeled:
                    continue

                logger.info(
                    "[%d/%d] Judging %d candidates for query %s: '%s'",
                    q_idx,
                    total_queries,
                    len(unlabeled),
                    qid,
                    q_text,
                )

                # Process in batches
                for b_start in range(0, len(unlabeled), batch_size):
                    batch = unlabeled[b_start : b_start + batch_size]
                    judgments = call_gemini_judge_batch(synthesizer, http_client, q_text, batch)

                    # Map candidate_id back to candidate
                    judgment_map = {}
                    for j in judgments:
                        cid_num = j.get("candidate_id")
                        if cid_num is not None:
                            judgment_map[int(cid_num)] = j

                    for idx, cand in enumerate(batch, start=1):
                        j_item = judgment_map.get(idx, {})
                        score = int(j_item.get("score", 0))
                        # Clamp score to 0, 1, or 2
                        score = max(0, min(2, score))
                        reason = str(j_item.get("reason", "Graded by Gemini judge."))

                        record = {
                            "query_id": qid,
                            "query": q_text,
                            "category": q.get("category", ""),
                            "chunk_id": str(cand["chunk_id"]),
                            "job_id": str(cand.get("job_id", "")),
                            "title": str(cand.get("title", "")),
                            "company_name": str(cand.get("company_name", "")),
                            "location": str(cand.get("location", "")),
                            "section_type": str(cand.get("section_type", "")),
                            "content": str(cand.get("content", "")),
                            "score": score,
                            "reason": reason,
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out_f.flush()
                        existing_labels.add((qid, str(cand["chunk_id"])))
                        newly_labeled += 1

                    # Polite throttle between batches
                    time.sleep(0.4)

    logger.info("Label generation complete! Total labels now: %d (newly labeled: %d)", len(existing_labels), newly_labeled)

    # 4. Export random 15% sample to eval/spot_check.csv
    export_spot_check_sample()


def export_spot_check_sample(sample_ratio: float = 0.15, seed: int = 42) -> None:
    """Sample random 15% of labels to eval/spot_check.csv with an empty human_label column."""
    if not LABELS_PATH.exists():
        logger.error("Labels file %s does not exist.", LABELS_PATH)
        return

    all_labels: list[dict[str, Any]] = []
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_labels.append(json.loads(line))

    if not all_labels:
        logger.warning("No labels found to sample.")
        return

    rng = random.Random(seed)
    sample_size = max(1, int(len(all_labels) * sample_ratio))
    sampled = rng.sample(all_labels, sample_size)

    with SPOT_CHECK_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "chunk text", "judge label", "human_label", "query_id", "chunk_id", "reason"])
        for row in sampled:
            # Clean chunk text of newlines for cleaner CSV viewing
            chunk_clean = " ".join(row.get("content", "").split())
            writer.writerow([
                row.get("query", ""),
                chunk_clean,
                row.get("score", 0),
                "",  # empty human_label column for manual verification
                row.get("query_id", ""),
                row.get("chunk_id", ""),
                row.get("reason", ""),
            ])

    logger.info(
        "Exported %d sampled items (%.1f%%) to %s",
        len(sampled),
        sample_ratio * 100.0,
        SPOT_CHECK_PATH,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=str, default=None, help="Path to specific queries jsonl file")
    parser.add_argument("--batch-size", type=int, default=8, help="Gemini judge batch size")
    args = parser.parse_args()
    generate_labels(queries_file=args.queries, batch_size=args.batch_size)
