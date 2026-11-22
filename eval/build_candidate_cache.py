import sys
import json
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from careerpilot.retriever import CareerPilotRetriever, point_to_dict
from careerpilot.reranker import build_candidate_passage

CACHE_DIR = ROOT_DIR / "eval" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = CACHE_DIR / "candidates_scored_50.json"

def main():
    print("Initializing retriever...", flush=True)
    retriever = CareerPilotRetriever()
    
    # 1. Load 90 queries
    with open(ROOT_DIR / "eval" / "queries.jsonl", encoding="utf-8") as f:
        easy_queries = [json.loads(line) for line in f if line.strip()]
    with open(ROOT_DIR / "eval" / "queries_hard.jsonl", encoding="utf-8") as f:
        hard_queries = [json.loads(line) for line in f if line.strip()]
    combined_queries = easy_queries + hard_queries
    print(f"Loaded {len(combined_queries)} queries ({len(easy_queries)} easy, {len(hard_queries)} hard).", flush=True)

    # 2. Embed all 90 queries in batch
    q_texts = [q["query"] for q in combined_queries]
    t0 = time.perf_counter()
    dense_vecs, sparse_vecs = retriever.embedder.embed_texts(q_texts, batch_size=32)
    embed_time = time.perf_counter() - t0
    print(f"Embedded 90 queries in {embed_time:.2f}s ({embed_time/len(q_texts)*1000:.1f} ms/query).", flush=True)

    # 3. Retrieve top-50 candidates for each query
    t0 = time.perf_counter()
    candidates_by_query = []
    all_pairs = []
    pair_to_query_cand = []

    for i, q in enumerate(combined_queries):
        qid = str(q.get("query_id") or q.get("id"))
        q_text = q["query"]
        dense_q = dense_vecs[i]
        sparse_q = sparse_vecs[i]
        
        scored_points = retriever.vector_store.search_hybrid(
            dense_query=dense_q,
            sparse_query=sparse_q,
            limit=50,
        )
        cands_50 = [point_to_dict(p) for p in scored_points]
        candidates_by_query.append({"query_info": q, "candidates": cands_50})

        for cand_idx, c in enumerate(cands_50):
            passage = build_candidate_passage(c)
            all_pairs.append([q_text, passage])
            pair_to_query_cand.append((i, cand_idx))

    search_time = time.perf_counter() - t0
    print(f"Retrieved 50 candidates for 90 queries ({len(all_pairs)} total pairs) in {search_time:.2f}s.", flush=True)

    # 4. Score all pairs with Reranker (FP16 & FP32 & max_len 192)
    print(f"Scoring {len(all_pairs)} pairs with BAAI/bge-reranker-v2-m3...", flush=True)
    
    # 4a. FP16 max_length 256
    retriever.reranker.use_fp16 = True
    if hasattr(retriever.reranker.model, "model") and retriever.reranker.model.model is not None:
        retriever.reranker.model.model.half()
    retriever.reranker.dtype = "float16"
    
    t0 = time.perf_counter()
    fp16_scores = retriever.reranker.compute_scores(all_pairs, batch_size=32, max_length=256)
    fp16_time = time.perf_counter() - t0
    print(f"FP16 max_len=256: scored {len(all_pairs)} pairs in {fp16_time:.2f}s ({len(all_pairs)/fp16_time:.1f} pairs/sec).", flush=True)

    # 4b. FP32 max_length 256
    retriever.reranker.use_fp16 = False
    if hasattr(retriever.reranker.model, "model") and retriever.reranker.model.model is not None:
        retriever.reranker.model.model.float()
    retriever.reranker.dtype = "float32"

    t0 = time.perf_counter()
    fp32_scores = retriever.reranker.compute_scores(all_pairs, batch_size=32, max_length=256)
    fp32_time = time.perf_counter() - t0
    print(f"FP32 max_len=256: scored {len(all_pairs)} pairs in {fp32_time:.2f}s ({len(all_pairs)/fp32_time:.1f} pairs/sec).", flush=True)

    # 4c. FP32 max_length 192
    t0 = time.perf_counter()
    len192_scores = retriever.reranker.compute_scores(all_pairs, batch_size=32, max_length=192)
    len192_time = time.perf_counter() - t0
    print(f"FP32 max_len=192: scored {len(all_pairs)} pairs in {len192_time:.2f}s ({len(all_pairs)/len192_time:.1f} pairs/sec).", flush=True)

    # 5. Populate candidate dicts with scores
    for pair_idx, (q_idx, c_idx) in enumerate(pair_to_query_cand):
        cand = candidates_by_query[q_idx]["candidates"][c_idx]
        cand["rerank_score"] = float(fp16_scores[pair_idx])
        cand["rerank_score_fp16"] = float(fp16_scores[pair_idx])
        cand["rerank_score_fp32"] = float(fp32_scores[pair_idx])
        cand["rerank_score_len192"] = float(len192_scores[pair_idx])

    # 6. Save cache to disk
    cache_payload = {
        "metadata": {
            "total_queries": len(combined_queries),
            "easy_count": len(easy_queries),
            "hard_count": len(hard_queries),
            "embed_time_s": embed_time,
            "search_time_s": search_time,
            "fp16_time_s": fp16_time,
            "fp32_time_s": fp32_time,
            "len192_time_s": len192_time,
            "fp16_pairs_per_sec": len(all_pairs) / fp16_time,
            "fp32_pairs_per_sec": len(all_pairs) / fp32_time,
            "len192_pairs_per_sec": len(all_pairs) / len192_time,
        },
        "query_candidates": candidates_by_query,
    }

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache_payload, f)
    print(f"Successfully cached 50 candidates and scores for all 90 queries to {CACHE_FILE}.", flush=True)

if __name__ == "__main__":
    main()
