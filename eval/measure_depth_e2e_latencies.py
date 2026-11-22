import json
import logging
import sys
import time
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from careerpilot.retriever import CareerPilotRetriever, point_to_dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("depth_timing")

QUERIES_EASY_PATH = ROOT_DIR / "eval" / "queries.jsonl"
QUERIES_HARD_PATH = ROOT_DIR / "eval" / "queries_hard.jsonl"
OUT_LATENCY_PATH = ROOT_DIR / "eval" / "cache" / "depth_latencies_fp32_192.json"


def main():
    queries = []
    if QUERIES_EASY_PATH.exists():
        with QUERIES_EASY_PATH.open("r", encoding="utf-8") as f:
            queries.extend([json.loads(l) for l in f if l.strip()])
    if QUERIES_HARD_PATH.exists():
        with QUERIES_HARD_PATH.open("r", encoding="utf-8") as f:
            queries.extend([json.loads(l) for l in f if l.strip()])

    logger.info("Loaded %d queries total.", len(queries))

    # Initialize reranker and retriever with FP32 and max_len=192
    from careerpilot.reranker import BGEReranker
    reranker = BGEReranker(use_fp16=False, max_length=192)
    retriever = CareerPilotRetriever(reranker=reranker)

    # 3 warmup queries
    logger.info("Running 3 warmup queries...")
    for q in queries[:3]:
        q_text = q["query"]
        dense_q, sparse_q = retriever.embedder.embed_query(q_text)
        hits = retriever.vector_store.search_hybrid(dense_q, sparse_q, limit=15)
        cands = [point_to_dict(p) for p in hits]
        _ = retriever.reranker.rerank(q_text, cands, top_k=15)

    results = {f"depth_{d}": {"depth": d, "precision": "fp32", "max_length": 192, "total_queries": len(queries), "raw_timings": []} for d in [10, 15, 20, 50]}

    logger.info("Executing benchmark across %d queries for depths [10, 15, 20, 50]...", len(queries))
    for idx, q in enumerate(queries, start=1):
        qid = str(q.get("query_id") or q.get("id"))
        q_text = q["query"]

        # Stage 1: Encode query (dense + sparse)
        t0 = time.perf_counter()
        dense_q, sparse_q = retriever.embedder.embed_query(q_text)
        t1 = time.perf_counter()
        enc_ms = (t1 - t0) * 1000.0

        # Stage 2: Qdrant Search (retrieve depth 50 candidates once)
        hits = retriever.vector_store.search_hybrid(dense_q, sparse_q, limit=50)
        t2 = time.perf_counter()
        search_ms = (t2 - t1) * 1000.0
        cands50 = [point_to_dict(p) for p in hits]

        # Stage 3: Measure rerank per depth
        for depth in [10, 15, 20, 50]:
            sub_cands = cands50[:depth]
            t_r0 = time.perf_counter()
            _ = retriever.reranker.rerank(q_text, sub_cands, top_k=min(20, depth), max_chunks_per_job=100)
            t_r1 = time.perf_counter()
            rerank_ms = (t_r1 - t_r0) * 1000.0

            total_ms = enc_ms + search_ms + rerank_ms
            results[f"depth_{depth}"]["raw_timings"].append({
                "query_id": qid,
                "query": q_text,
                "encoding_ms": round(enc_ms, 2),
                "search_ms": round(search_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
            })

        if idx % 15 == 0:
            logger.info("Progress: [%d/%d] queries benchmarked", idx, len(queries))

    # Compute p50, p95 and stage summaries from the raw per-query timings
    final_output = {}
    for depth in [10, 15, 20, 50]:
        key = f"depth_{depth}"
        records = results[key]["raw_timings"]
        lats_ms = [r["total_ms"] for r in records]
        enc_list = [r["encoding_ms"] for r in records]
        search_list = [r["search_ms"] for r in records]
        rerank_list = [r["rerank_ms"] for r in records]

        p50 = float(np.percentile(lats_ms, 50))
        p95 = float(np.percentile(lats_ms, 95))
        mean_enc = float(np.mean(enc_list))
        mean_search = float(np.mean(search_list))
        mean_rerank = float(np.mean(rerank_list))
        mean_total = float(np.mean(lats_ms))

        logger.info(
            "Depth %d: p50=%.1f ms, p95=%.1f ms (Stages: enc=%.1fms, search=%.1fms, rerank=%.1fms, total_mean=%.1fms)",
            depth, p50, p95, mean_enc, mean_search, mean_rerank, mean_total
        )

        final_output[key] = {
            "depth": depth,
            "precision": "fp32",
            "max_length": 192,
            "total_queries": len(queries),
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
            "stage_latency": {
                "encoding_ms": round(mean_enc, 1),
                "search_ms": round(mean_search, 1),
                "rerank_ms": round(mean_rerank, 1),
                "total_ms": round(mean_total, 1),
            },
            "raw_timings": records,
        }

    OUT_LATENCY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_LATENCY_PATH.open("w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    logger.info("Saved depth latencies with per-query raw timings to %s", OUT_LATENCY_PATH)


if __name__ == "__main__":
    main()
