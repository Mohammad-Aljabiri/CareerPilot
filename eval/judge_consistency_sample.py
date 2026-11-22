import json
import logging
import random
import time
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import httpx
from sklearn.metrics import cohen_kappa_score
from careerpilot.config import get_settings
from eval.generate_labels import JUDGE_PROMPT_TEMPLATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("judge_consistency")

ROOT_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = ROOT_DIR / "eval" / "labels.jsonl"
OUT_SAMPLE_PATH = ROOT_DIR / "eval" / "cache" / "judge_agreement_300.json"


def call_judge_api(
    client: httpx.Client,
    api_key: str,
    query: str,
    batch_candidates: list[dict[str, Any]],
    model_name: str = "gemini-3.5-flash-lite",
    max_retries: int = 5,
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
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        labels = [json.loads(line) for line in f if line.strip()]

    logger.info("Loaded %d labels from %s", len(labels), LABELS_PATH)

    # Fixed seed 42 sample of 300
    random.seed(42)
    sample_300 = random.sample(labels, 300)
    logger.info("Sampled 300 candidate pairs with seed=42.")

    # Group by query
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in sample_300:
        grouped.setdefault(item["query_id"], []).append(item)

    BATCH_SIZE = 25
    batches: list[dict[str, Any]] = []
    for qid, c_list in grouped.items():
        q_text = c_list[0]["query"]
        for i in range(0, len(c_list), BATCH_SIZE):
            batches.append({
                "query_id": qid,
                "query_text": q_text,
                "candidates": c_list[i : i + BATCH_SIZE],
            })

    logger.info("Prepared %d batches across %d queries to re-judge.", len(batches), len(grouped))

    api_key = get_settings().gemini_api_key
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")

    y_orig: list[int] = []
    y_rejudged: list[int] = []
    rejudged_records: list[dict[str, Any]] = []

    with httpx.Client(timeout=40.0) as client:
        for b_idx, b_info in enumerate(batches, start=1):
            b_cands = b_info["candidates"]
            q_text = b_info["query_text"]
            logger.info("[%d/%d] Re-judging batch for '%s' (%d candidates)...", b_idx, len(batches), b_info["query_id"], len(b_cands))

            judgments = call_judge_api(
                client=client,
                api_key=api_key,
                query=q_text,
                batch_candidates=b_cands,
                model_name="gemini-3.5-flash-lite",
            )
            j_map = {int(j["candidate_id"]): j for j in judgments if j.get("candidate_id") is not None}

            for idx, cand in enumerate(b_cands, start=1):
                j_item = j_map.get(idx, {})
                re_score = int(j_item.get("score", 0))
                orig_score = int(cand["score"])

                y_orig.append(orig_score)
                y_rejudged.append(re_score)
                rejudged_records.append({
                    "query_id": cand["query_id"],
                    "chunk_id": cand["chunk_id"],
                    "original_score": orig_score,
                    "rejudged_score": re_score,
                    "original_model": "gemini-3.1-flash-lite",
                    "rejudged_model": "gemini-3.5-flash-lite",
                    "reason_original": cand.get("reason", ""),
                    "reason_rejudged": j_item.get("reason", ""),
                })
            time.sleep(1.0)

    # Compute exact agreement and quadratic weighted kappa
    matches = sum(1 for o, r in zip(y_orig, y_rejudged) if o == r)
    exact_agreement = matches / len(y_orig)
    qw_kappa = cohen_kappa_score(y_orig, y_rejudged, weights="quadratic")
    linear_kappa = cohen_kappa_score(y_orig, y_rejudged, weights="linear")
    unweighted_kappa = cohen_kappa_score(y_orig, y_rejudged)

    logger.info("=== Inter-Judge Consistency Results (Sample n=%d) ===", len(y_orig))
    logger.info("Exact Agreement: %.2f%% (%d/%d)", exact_agreement * 100.0, matches, len(y_orig))
    logger.info("Quadratic Weighted Cohen's Kappa: %.4f", qw_kappa)
    logger.info("Linear Weighted Cohen's Kappa: %.4f", linear_kappa)
    logger.info("Unweighted Cohen's Kappa: %.4f", unweighted_kappa)

    result_summary = {
        "sample_size": len(y_orig),
        "seed": 42,
        "original_judge": "gemini-3.1-flash-lite",
        "extended_judge": "gemini-3.5-flash-lite",
        "exact_agreement": exact_agreement,
        "exact_agreement_pct": round(exact_agreement * 100.0, 2),
        "quadratic_weighted_kappa": round(qw_kappa, 4),
        "linear_weighted_kappa": round(linear_kappa, 4),
        "unweighted_kappa": round(unweighted_kappa, 4),
        "kappa_threshold_met": bool(qw_kappa >= 0.70),
        "records": rejudged_records,
    }

    OUT_SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_SAMPLE_PATH.open("w", encoding="utf-8") as f:
        json.dump(result_summary, f, indent=2)

    logger.info("Results saved to %s", OUT_SAMPLE_PATH)


if __name__ == "__main__":
    main()
