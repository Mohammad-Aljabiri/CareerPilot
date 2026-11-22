import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import httpx
from careerpilot.config import get_settings
from eval.generate_labels import JUDGE_PROMPT_TEMPLATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("judge_extended")

ORIGINAL_LABELS_PATH = ROOT_DIR / "eval" / "labels.jsonl"
EXTENDED_LABELS_PATH = ROOT_DIR / "eval" / "labels_extended.jsonl"
UNJUDGED_CACHE_PATH = ROOT_DIR / "eval" / "cache" / "unjudged_candidates.json"
CANDIDATES_50_CACHE = ROOT_DIR / "eval" / "cache" / "candidates_scored_50.json"


def call_judge_api(
    client: httpx.Client,
    api_key: str,
    query: str,
    batch_candidates: list[dict[str, Any]],
    max_retries: int = 10,
) -> list[dict[str, Any]]:
    blocks: list[str] = []
    for idx, c in enumerate(batch_candidates, start=1):
        content = c.get("content", "").strip()
        if len(content) > 500:
            content = content[:500] + "... [truncated]"
        title = c.get("title", "Untitled Role")
        company = c.get("company_name", "Unknown Company")
        location = c.get("location", "Not Specified")
        section = c.get("section_title") or c.get("section_type", "General")
        blocks.append(
            f"[Candidate {idx}]\nTitle: {title}\nCompany: {company} | Location: {location} | Section: {section}\nContent: {content}"
        )

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=query,
        candidate_blocks="\n\n".join(blocks),
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }

    # Primary and fallback models
    models_to_try = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

    for attempt in range(1, max_retries + 1):
        model_name = models_to_try[(attempt - 1) % len(models_to_try)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = client.post(url, json=payload, timeout=35.0)
            if resp.status_code == 200:
                data = resp.json()
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`")
                    if raw_text.startswith("json"):
                        raw_text = raw_text[4:]
                    raw_text = raw_text.strip()
                judgments = json.loads(raw_text)
                if isinstance(judgments, list):
                    return judgments
            elif resp.status_code in (429, 503):
                sleep_sec = 4.0 * attempt + 2.0
                logger.warning("[%s] Attempt %d: status %d (%s), sleeping %.1fs...", model_name, attempt, resp.status_code, resp.reason_phrase, sleep_sec)
                time.sleep(sleep_sec)
                continue
            else:
                logger.warning("[%s] Attempt %d: status %d: %s", model_name, attempt, resp.status_code, resp.text[:120])
        except Exception as e:
            logger.warning("[%s] Attempt %d exception: %s", model_name, attempt, e)

        time.sleep(3.0 * attempt)

    raise RuntimeError(f"Failed to judge batch for query '{query}' after {max_retries} retries.")


def main():
    if not ORIGINAL_LABELS_PATH.exists():
        raise FileNotFoundError(f"Missing {ORIGINAL_LABELS_PATH}")

    if not EXTENDED_LABELS_PATH.exists():
        shutil.copyfile(ORIGINAL_LABELS_PATH, EXTENDED_LABELS_PATH)

    existing: set[tuple[str, str]] = set()
    with EXTENDED_LABELS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                    existing.add((str(r["query_id"]), str(r["chunk_id"])))
                except Exception:
                    pass
    logger.info("Existing valid labels in %s: %d", EXTENDED_LABELS_PATH, len(existing))

    with UNJUDGED_CACHE_PATH.open("r", encoding="utf-8") as f:
        unjudged = json.load(f)

    pending = [c for c in unjudged if (str(c["query_id"]), str(c["chunk_id"])) not in existing]
    logger.info("Pending unjudged candidates: %d", len(pending))
    if not pending:
        logger.info("All candidates already judged!")
        return

    # Compute rank priority from candidate cache
    ranks: dict[tuple[str, str], int] = {}
    if CANDIDATES_50_CACHE.exists():
        with CANDIDATES_50_CACHE.open("r", encoding="utf-8") as f:
            cdata = json.load(f)
            for q_entry in cdata.get("query_candidates", []):
                qid = str(q_entry["query_info"].get("query_id") or q_entry["query_info"].get("id"))
                cands = q_entry["candidates"]
                for r, c in enumerate(cands, start=1):
                    cid = str(c.get("chunk_id") or c.get("id"))
                    ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)
                sorted_rerank = sorted(cands, key=lambda x: x.get("rerank_score_fp16", -999.0), reverse=True)
                for r, c in enumerate(sorted_rerank, start=1):
                    cid = str(c.get("chunk_id") or c.get("id"))
                    ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)
                sorted_len192 = sorted(cands, key=lambda x: x.get("rerank_score_len192", -999.0), reverse=True)
                for r, c in enumerate(sorted_len192, start=1):
                    cid = str(c.get("chunk_id") or c.get("id"))
                    ranks[(qid, cid)] = min(ranks.get((qid, cid), 999), r)

    # Sort pending candidates by: min rank first (<= 10, <= 15, <= 20, <= 50, then 999), then query_id
    def sort_key(c: dict[str, Any]) -> tuple[int, str]:
        qid = str(c["query_id"])
        cid = str(c["chunk_id"])
        r = ranks.get((qid, cid), 999)
        return (r, qid)

    pending.sort(key=sort_key)

    # Group pending candidates by query while preserving rank order
    grouped: dict[str, list[dict[str, Any]]] = {}
    for c in pending:
        grouped.setdefault(c["query_id"], []).append(c)

    # Batch size 25 candidates
    BATCH_SIZE = 25
    batches: list[dict[str, Any]] = []
    for qid, c_list in grouped.items():
        q_text = c_list[0]["query"]
        for i in range(0, len(c_list), BATCH_SIZE):
            batches.append({
                "query_id": qid,
                "query_text": q_text,
                "candidates": c_list[i : i + BATCH_SIZE],
                "min_rank": min(ranks.get((str(qid), str(c["chunk_id"])), 999) for c in c_list[i : i + BATCH_SIZE]),
            })

    # Sort batches by min_rank so top-rank batches are evaluated first
    batches.sort(key=lambda b: b["min_rank"])

    total_batches = len(batches)
    logger.info("Total batches to evaluate: %d (batch_size=%d)", total_batches, BATCH_SIZE)

    api_key = get_settings().gemini_api_key
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")

    t0 = time.perf_counter()
    newly_added = 0

    with httpx.Client(timeout=40.0) as client:
        with EXTENDED_LABELS_PATH.open("a", encoding="utf-8") as out_f:
            for b_idx, b_info in enumerate(batches, start=1):
                b_cands = b_info["candidates"]
                qid = b_info["query_id"]
                q_text = b_info["query_text"]
                min_r = b_info["min_rank"]

                judgments = call_judge_api(
                    client=client,
                    api_key=api_key,
                    query=q_text,
                    batch_candidates=b_cands,
                    max_retries=10,
                )

                j_map = {int(j["candidate_id"]): j for j in judgments if j.get("candidate_id") is not None}
                for idx, cand in enumerate(b_cands, start=1):
                    j_item = j_map.get(idx, {})
                    score = int(j_item.get("score", 0))
                    score = max(0, min(2, score))
                    reason = str(j_item.get("reason", "Blinded LLM evaluation."))
                    rec = {
                        "query_id": qid,
                        "query": q_text,
                        "category": cand.get("category", ""),
                        "chunk_id": str(cand["chunk_id"]),
                        "job_id": str(cand.get("job_id", "")),
                        "title": str(cand.get("title", "")),
                        "company_name": str(cand.get("company_name", "")),
                        "location": str(cand.get("location", "")),
                        "section_type": str(cand.get("section_type", "")),
                        "section_title": str(cand.get("section_title", "")),
                        "content": str(cand.get("content", "")),
                        "score": score,
                        "reason": reason,
                        "added_after_pooling": True,
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    newly_added += 1

                out_f.flush()

                if b_idx % 5 == 0 or b_idx == total_batches:
                    elapsed = time.perf_counter() - t0
                    rate = newly_added / elapsed if elapsed > 0 else 0
                    logger.info(
                        "Progress: [%d/%d batches, rank ~%d] %d added (%.1f cands/sec, %.1f min elapsed)",
                        b_idx,
                        total_batches,
                        min_r,
                        newly_added,
                        rate,
                        elapsed / 60.0,
                    )

                # Polite delay of 4.1s ensures <= 14.6 RPM (well below Google 15 RPM limit)
                time.sleep(4.1)

    elapsed = time.perf_counter() - t0
    logger.info("Complete! Newly added: %d labels in %.1fs (%.1f min).", newly_added, elapsed, elapsed / 60.0)


if __name__ == "__main__":
    main()
