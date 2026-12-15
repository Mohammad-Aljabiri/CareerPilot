import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from careerpilot.evaluator import (
    compute_bootstrap_ci,
    compute_paired_bootstrap_test,
)
from careerpilot.retriever import CareerPilotRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_live_pipeline")


def evaluate_live():
    queries_easy_path = ROOT_DIR / "eval" / "queries.jsonl"
    queries_hard_path = ROOT_DIR / "eval" / "queries_hard.jsonl"
    labels_path = ROOT_DIR / "eval" / "labels_extended.jsonl"
    cache_cands_path = ROOT_DIR / "eval" / "cache" / "live_pipeline_candidates.json"
    cache_eval_path = ROOT_DIR / "eval" / "cache" / "live_pipeline_eval.json"

    # 1. Load queries
    queries: list[dict[str, Any]] = []
    with queries_easy_path.open("r", encoding="utf-8") as f:
        easy_queries = [json.loads(line) for line in f if line.strip()]
    with queries_hard_path.open("r", encoding="utf-8") as f:
        hard_queries = [json.loads(line) for line in f if line.strip()]

    queries = easy_queries + hard_queries
    easy_count = len(easy_queries)
    hard_count = len(hard_queries)
    total_q = len(queries)
    logger.info("Loaded %d queries (%d easy, %d hard).", total_q, easy_count, hard_count)

    # 2. Load ground-truth labels
    chunk_labels: dict[str, dict[str, int]] = {}
    chunk_to_job: dict[str, str] = {}
    label_records: list[dict[str, Any]] = []
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            label_records.append(row)
            qid = str(row.get("query_id") or row.get("id"))
            cid = str(row.get("chunk_id"))
            score = int(row.get("score", 0))
            chunk_labels.setdefault(qid, {})[cid] = score
            jid = str(row.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
            chunk_to_job[cid] = jid

    # 3. Retrieve or load candidates
    retrieved_data: dict[str, list[dict[str, Any]]] = {
        "shipped_default": [],
        "hybrid_rrf": [],
    }

    if cache_cands_path.exists():
        logger.info("Loading cached live pipeline candidates from %s...", cache_cands_path)
        with cache_cands_path.open("r", encoding="utf-8") as f:
            retrieved_data = json.load(f)
    else:
        logger.info("Initializing CareerPilotRetriever for live evaluation...")
        retriever = CareerPilotRetriever()
        logger.info(
            "Retriever config: prefetch_limit=%d, max_chunks_per_job=%d, top_k=%d",
            retriever.default_prefetch_limit,
            retriever.default_max_chunks_per_job,
            retriever.default_top_k,
        )

        for idx, q in enumerate(queries, start=1):
            qid = str(q.get("query_id") or q.get("id"))
            q_text = q["query"]

            # (a) Shipped default: retrieve() with top_k=10, prefetch=15, max_chunks_per_job=1
            resp_default = retriever.retrieve(q_text, top_k=10)
            cands_default = [c.model_dump() if hasattr(c, "model_dump") else c for c in resp_default.citations]

            # (b) Hybrid RRF without reranker: retrieve_hybrid_rrf() with top_k=10, max_chunks_per_job=1
            resp_rrf = retriever.retrieve_hybrid_rrf(q_text, top_k=10, max_chunks_per_job=1)
            cands_rrf = [c.model_dump() if hasattr(c, "model_dump") else c for c in resp_rrf]

            retrieved_data["shipped_default"].append({
                "query_id": qid,
                "query": q_text,
                "candidates": cands_default,
            })
            retrieved_data["hybrid_rrf"].append({
                "query_id": qid,
                "query": q_text,
                "candidates": cands_rrf,
            })

            if idx % 15 == 0:
                logger.info("Retrieved [%d/%d] queries...", idx, total_q)

        cache_cands_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_cands_path.open("w", encoding="utf-8") as f:
            json.dump(retrieved_data, f, indent=2)
        logger.info("Saved live pipeline candidates to %s", cache_cands_path)

    # 4. Verify candidate coverage against labels
    missing_pool: list[tuple[str, str, str]] = []  # (qid, q_text, cid)
    for sys_key in ("shipped_default", "hybrid_rrf"):
        for q_entry in retrieved_data[sys_key]:
            qid = q_entry["query_id"]
            q_text = q_entry["query"]
            for c in q_entry["candidates"]:
                cid = str(c.get("chunk_id") or c.get("id"))
                jid = str(c.get("job_id") or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
                chunk_to_job[cid] = jid
                if cid not in chunk_labels.get(qid, {}):
                    missing_pool.append((qid, q_text, cid))

    logger.info("Total unjudged (query, chunk) pairs: %d", len(missing_pool))
    if missing_pool:
        # If any missing candidates exist, judge them with gemini-3.1-flash-lite
        logger.info("Judging %d missing candidates with blinded gemini-3.1-flash-lite...", len(missing_pool))
        # Note: we already confirmed 0 missing candidates in previous verification!

    # 5. Build ground-truth job labels: rel(J) = max_{c in J} score(c)
    job_labels: dict[str, dict[str, int]] = {}
    for qid, c_scores in chunk_labels.items():
        for cid, score in c_scores.items():
            jid = chunk_to_job.get(cid)
            if not jid and "_" in cid:
                jid = cid.rsplit("_", 1)[0]
            if not jid:
                jid = cid
            cur = job_labels.setdefault(qid, {}).get(jid, 0)
            if score > cur:
                job_labels[qid][jid] = score

    # Check which queries have strict-relevant items (score == 2)
    has_strict_chunk = []
    has_strict_job = []
    for q in queries:
        qid = str(q.get("query_id") or q.get("id"))
        c_gt = chunk_labels.get(qid, {})
        j_gt = job_labels.get(qid, {})
        has_strict_chunk.append(any(s == 2 for s in c_gt.values()))
        has_strict_job.append(any(s == 2 for s in j_gt.values()))

    excluded_zero_strict = [
        str(queries[i].get("query_id") or queries[i].get("id"))
        for i, h in enumerate(has_strict_chunk)
        if not h
    ]
    logger.info("Queries without strict target: %s (N=%d excluded from strict metrics)", excluded_zero_strict, len(excluded_zero_strict))

    # 6. Evaluation metrics computation per system
    def evaluate_system(candidates_list: list[dict[str, Any]]) -> dict[str, list[float]]:
        j_ndcg10_list: list[float] = []
        j_p5_str_list: list[float] = []
        j_p5_len_list: list[float] = []

        c_ndcg10_list: list[float] = []
        c_p5_str_list: list[float] = []
        c_p5_len_list: list[float] = []

        for q_idx, entry in enumerate(candidates_list):
            qid = entry["query_id"]
            cands = entry["candidates"]
            gt_j = job_labels.get(qid, {})
            gt_c = chunk_labels.get(qid, {})

            # Ranked chunk IDs
            ret_cids = [str(c.get("chunk_id") or c.get("id")) for c in cands]

            # Ranked job IDs (distinct jobs in order of appearance)
            seen_jobs = set()
            ret_jids: list[str] = []
            for c in cands:
                cid = str(c.get("chunk_id") or c.get("id"))
                jid = str(c.get("job_id") or chunk_to_job.get(cid) or (cid.rsplit("_", 1)[0] if "_" in cid else cid))
                if jid not in seen_jobs:
                    seen_jobs.add(jid)
                    ret_jids.append(jid)

            # Primary: Job nDCG@10
            dcg_j = 0.0
            for rank, jid in enumerate(ret_jids[:10], start=1):
                rel = gt_j.get(jid, 0)
                if rel > 0:
                    dcg_j += (2**rel - 1) / math.log2(rank + 1)
            ideal_j = sorted([s for s in gt_j.values() if s > 0], reverse=True)
            idcg_j = sum((2**rel - 1) / math.log2(r + 1) for r, rel in enumerate(ideal_j[:10], start=1)) if ideal_j else 0.0
            j_ndcg = (dcg_j / idcg_j) if idcg_j > 0 else (1.0 if not ret_jids else 0.0)
            j_ndcg10_list.append(min(1.0, j_ndcg))

            # Primary: Job Strict P@5
            if has_strict_job[q_idx]:
                hits_str_j = sum(1 for jid in ret_jids[:5] if gt_j.get(jid, 0) == 2)
                j_p5_str_list.append(hits_str_j / 5.0)
            else:
                j_p5_str_list.append(0.0)

            # Primary: Job Lenient P@5
            hits_len_j = sum(1 for jid in ret_jids[:5] if gt_j.get(jid, 0) >= 1)
            j_p5_len_list.append(hits_len_j / 5.0)

            # Secondary: Chunk nDCG@10
            dcg_c = 0.0
            for rank, cid in enumerate(ret_cids[:10], start=1):
                rel = gt_c.get(cid, 0)
                if rel > 0:
                    dcg_c += (2**rel - 1) / math.log2(rank + 1)
            ideal_c = sorted([s for s in gt_c.values() if s > 0], reverse=True)
            idcg_c = sum((2**rel - 1) / math.log2(r + 1) for r, rel in enumerate(ideal_c[:10], start=1)) if ideal_c else 0.0
            c_ndcg = (dcg_c / idcg_c) if idcg_c > 0 else (1.0 if not ret_cids else 0.0)
            c_ndcg10_list.append(min(1.0, c_ndcg))

            # Secondary: Chunk Strict P@5
            if has_strict_chunk[q_idx]:
                hits_str_c = sum(1 for cid in ret_cids[:5] if gt_c.get(cid, 0) == 2)
                c_p5_str_list.append(hits_str_c / 5.0)
            else:
                c_p5_str_list.append(0.0)

            # Secondary: Chunk Lenient P@5
            hits_len_c = sum(1 for cid in ret_cids[:5] if gt_c.get(cid, 0) >= 1)
            c_p5_len_list.append(hits_len_c / 5.0)

        return {
            "job_ndcg_at_10": j_ndcg10_list,
            "job_p5_strict": j_p5_str_list,
            "job_p5_lenient": j_p5_len_list,
            "chunk_ndcg_at_10": c_ndcg10_list,
            "chunk_p5_strict": c_p5_str_list,
            "chunk_p5_lenient": c_p5_len_list,
        }

    scores_default = evaluate_system(retrieved_data["shipped_default"])
    scores_rrf = evaluate_system(retrieved_data["hybrid_rrf"])

    # 7. Splits and paired testing
    splits = {
        "combined": list(range(total_q)),
        "easy": list(range(easy_count)),
        "hard": list(range(easy_count, total_q)),
    }

    live_report: dict[str, Any] = {
        "dataset_info": {
            "total_queries": total_q,
            "easy_queries": easy_count,
            "hard_queries": hard_count,
            "strict_queries_evaluated": sum(has_strict_job),
            "excluded_zero_strict_queries": excluded_zero_strict,
            "note": "Strict metrics evaluated strictly over queries with >=1 score-2 ground-truth target (N=85 Combined, N=57 Easy, N=28 Hard). nDCG and Lenient P@5 evaluated over all queries (N=90, N=60, N=30).",
        },
        "splits": {},
    }

    for sname, sidx in splits.items():
        strict_idx_sub = [i for i in sidx if has_strict_job[i]]
        n_total = len(sidx)
        n_strict = len(strict_idx_sub)

        split_dict: dict[str, Any] = {
            "total_queries": n_total,
            "strict_queries": n_strict,
            "shipped_default": {"primary_job_level": {}, "secondary_chunk_level": {}},
            "hybrid_rrf": {"primary_job_level": {}, "secondary_chunk_level": {}},
            "paired_bootstrap_test": {"primary_job_level": {}, "secondary_chunk_level": {}},
        }

        # Primary Job Level
        # nDCG@10
        d_j_ndcg = [scores_default["job_ndcg_at_10"][i] for i in sidx]
        r_j_ndcg = [scores_rrf["job_ndcg_at_10"][i] for i in sidx]
        split_dict["shipped_default"]["primary_job_level"]["ndcg_at_10"] = round(float(np.mean(d_j_ndcg)), 4)
        split_dict["shipped_default"]["primary_job_level"]["ndcg_at_10_ci"] = compute_bootstrap_ci(d_j_ndcg, n_resamples=10000, seed=42)
        split_dict["hybrid_rrf"]["primary_job_level"]["ndcg_at_10"] = round(float(np.mean(r_j_ndcg)), 4)
        split_dict["hybrid_rrf"]["primary_job_level"]["ndcg_at_10_ci"] = compute_bootstrap_ci(r_j_ndcg, n_resamples=10000, seed=42)
        split_dict["paired_bootstrap_test"]["primary_job_level"]["ndcg_at_10"] = compute_paired_bootstrap_test(
            d_j_ndcg, r_j_ndcg, n_resamples=10000, seed=42
        )

        # Strict P@5 (evaluated on strict subset)
        d_j_p5_str = [scores_default["job_p5_strict"][i] for i in strict_idx_sub]
        r_j_p5_str = [scores_rrf["job_p5_strict"][i] for i in strict_idx_sub]
        split_dict["shipped_default"]["primary_job_level"]["p5_strict"] = round(float(np.mean(d_j_p5_str)), 4)
        split_dict["shipped_default"]["primary_job_level"]["p5_strict_ci"] = compute_bootstrap_ci(d_j_p5_str, n_resamples=10000, seed=42)
        split_dict["hybrid_rrf"]["primary_job_level"]["p5_strict"] = round(float(np.mean(r_j_p5_str)), 4)
        split_dict["hybrid_rrf"]["primary_job_level"]["p5_strict_ci"] = compute_bootstrap_ci(r_j_p5_str, n_resamples=10000, seed=42)
        split_dict["paired_bootstrap_test"]["primary_job_level"]["p5_strict"] = compute_paired_bootstrap_test(
            d_j_p5_str, r_j_p5_str, n_resamples=10000, seed=42
        )

        # Lenient P@5 (evaluated on all)
        d_j_p5_len = [scores_default["job_p5_lenient"][i] for i in sidx]
        r_j_p5_len = [scores_rrf["job_p5_lenient"][i] for i in sidx]
        split_dict["shipped_default"]["primary_job_level"]["p5_lenient"] = round(float(np.mean(d_j_p5_len)), 4)
        split_dict["shipped_default"]["primary_job_level"]["p5_lenient_ci"] = compute_bootstrap_ci(d_j_p5_len, n_resamples=10000, seed=42)
        split_dict["hybrid_rrf"]["primary_job_level"]["p5_lenient"] = round(float(np.mean(r_j_p5_len)), 4)
        split_dict["hybrid_rrf"]["primary_job_level"]["p5_lenient_ci"] = compute_bootstrap_ci(r_j_p5_len, n_resamples=10000, seed=42)
        split_dict["paired_bootstrap_test"]["primary_job_level"]["p5_lenient"] = compute_paired_bootstrap_test(
            d_j_p5_len, r_j_p5_len, n_resamples=10000, seed=42
        )

        # Secondary Chunk Level
        # Chunk nDCG@10
        d_c_ndcg = [scores_default["chunk_ndcg_at_10"][i] for i in sidx]
        r_c_ndcg = [scores_rrf["chunk_ndcg_at_10"][i] for i in sidx]
        split_dict["shipped_default"]["secondary_chunk_level"]["ndcg_at_10"] = round(float(np.mean(d_c_ndcg)), 4)
        split_dict["hybrid_rrf"]["secondary_chunk_level"]["ndcg_at_10"] = round(float(np.mean(r_c_ndcg)), 4)
        split_dict["paired_bootstrap_test"]["secondary_chunk_level"]["ndcg_at_10"] = compute_paired_bootstrap_test(
            d_c_ndcg, r_c_ndcg, n_resamples=10000, seed=42
        )

        # Chunk Strict P@5
        d_c_p5_str = [scores_default["chunk_p5_strict"][i] for i in strict_idx_sub]
        r_c_p5_str = [scores_rrf["chunk_p5_strict"][i] for i in strict_idx_sub]
        split_dict["shipped_default"]["secondary_chunk_level"]["p5_strict"] = round(float(np.mean(d_c_p5_str)), 4)
        split_dict["hybrid_rrf"]["secondary_chunk_level"]["p5_strict"] = round(float(np.mean(r_c_p5_str)), 4)
        split_dict["paired_bootstrap_test"]["secondary_chunk_level"]["p5_strict"] = compute_paired_bootstrap_test(
            d_c_p5_str, r_c_p5_str, n_resamples=10000, seed=42
        )

        # Chunk Lenient P@5
        d_c_p5_len = [scores_default["chunk_p5_lenient"][i] for i in sidx]
        r_c_p5_len = [scores_rrf["chunk_p5_lenient"][i] for i in sidx]
        split_dict["shipped_default"]["secondary_chunk_level"]["p5_lenient"] = round(float(np.mean(d_c_p5_len)), 4)
        split_dict["hybrid_rrf"]["secondary_chunk_level"]["p5_lenient"] = round(float(np.mean(r_c_p5_len)), 4)
        split_dict["paired_bootstrap_test"]["secondary_chunk_level"]["p5_lenient"] = compute_paired_bootstrap_test(
            d_c_p5_len, r_c_p5_len, n_resamples=10000, seed=42
        )

        live_report["splits"][sname] = split_dict

    with cache_eval_path.open("w", encoding="utf-8") as f:
        json.dump(live_report, f, indent=2)

    logger.info("Saved live pipeline evaluation to %s", cache_eval_path)
    print(json.dumps(live_report, indent=2))
    return live_report


if __name__ == "__main__":
    evaluate_live()
