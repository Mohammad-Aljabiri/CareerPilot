import json
import logging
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
logger = logging.getLogger("rejudge_original")

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTENDED_LABELS_PATH = ROOT_DIR / "eval" / "labels_extended.jsonl"


def call_judge_api(
    client: httpx.Client,
    api_key: str,
    query: str,
    batch_candidates: list[dict[str, Any]],
    model_name: str = "gemini-3.1-flash-lite",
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

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"

    for attempt in range(1, max_retries + 1):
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
                sleep_sec = 3.0 * attempt + 2.0
                logger.warning("[%s] Attempt %d: status %d, sleeping %.1fs...", model_name, attempt, resp.status_code, sleep_sec)
                time.sleep(sleep_sec)
                continue
            else:
                logger.warning("[%s] Attempt %d: status %d: %s", model_name, attempt, resp.status_code, resp.text[:120])
        except Exception as e:
            logger.warning("[%s] Attempt %d exception: %s", model_name, attempt, e)

        time.sleep(2.0 * attempt)

    raise RuntimeError(f"Failed to judge batch for query '{query}' after {max_retries} retries.")


def main():
    with EXTENDED_LABELS_PATH.open("r", encoding="utf-8") as f:
        all_labels = [json.loads(line) for line in f if line.strip()]

    target_indices = [i for i, r in enumerate(all_labels) if r.get("judge_model") == "gemini-3.5-flash-lite"]
    logger.info("Found %d labels needing re-judging with original model gemini-3.1-flash-lite", len(target_indices))

    if not target_indices:
        logger.info("All labels already judged with original model!")
        return

    # Group by query
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx in target_indices:
        r = all_labels[idx]
        grouped.setdefault(r["query_id"], []).append((idx, r))

    BATCH_SIZE = 25
    batches: list[dict[str, Any]] = []
    for qid, items in grouped.items():
        q_text = items[0][1]["query"]
        for i in range(0, len(items), BATCH_SIZE):
            chunk_items = items[i : i + BATCH_SIZE]
            batches.append({
                "query_id": qid,
                "query_text": q_text,
                "items": chunk_items,
            })

    logger.info("Prepared %d batches to re-judge with gemini-3.1-flash-lite", len(batches))

    api_key = get_settings().gemini_api_key
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")

    with httpx.Client(timeout=40.0) as client:
        for b_idx, b_info in enumerate(batches, start=1):
            items = b_info["items"]
            q_text = b_info["query_text"]
            b_cands = [item[1] for item in items]

            logger.info("[%d/%d] Judging batch for '%s' (%d candidates)...", b_idx, len(batches), b_info["query_id"], len(b_cands))

            judgments = call_judge_api(
                client=client,
                api_key=api_key,
                query=q_text,
                batch_candidates=b_cands,
                model_name="gemini-3.1-flash-lite",
            )
            j_map = {int(j["candidate_id"]): j for j in judgments if j.get("candidate_id") is not None}

            for cand_pos, (orig_idx, cand) in enumerate(items, start=1):
                j_item = j_map.get(cand_pos, {})
                score = int(j_item.get("score", cand.get("score", 0)))
                score = max(0, min(2, score))
                reason = str(j_item.get("reason", cand.get("reason", "Blinded LLM evaluation.")))

                all_labels[orig_idx]["score"] = score
                all_labels[orig_idx]["reason"] = reason
                all_labels[orig_idx]["judge_model"] = "gemini-3.1-flash-lite"

            time.sleep(1.0)

            # Checkpoint every 5 batches
            if b_idx % 5 == 0 or b_idx == len(batches):
                with EXTENDED_LABELS_PATH.open("w", encoding="utf-8") as out_f:
                    for r in all_labels:
                        out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                logger.info("Progress checkpoint saved (%d/%d batches).", b_idx, len(batches))

    logger.info("Re-judging complete! All %d labels in %s now use gemini-3.1-flash-lite.", len(all_labels), EXTENDED_LABELS_PATH)


if __name__ == "__main__":
    main()
