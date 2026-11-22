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

    results = {}

    for depth in [10, 15, 20, 50]:
        logger.info("Timing Depth %d across all %d queries (FP32, max_len=192)...", depth, len(queries))
        lats_ms = []
        enc_ms = []
        search_ms = []
        rerank_ms = []

        for q in queries:
            q_text = q["query"]
            t_start = time.perf_counter()

            # Stage 1: Encode
            t0 = time.perf_counter()
            dense_q, sparse_q = retriever.embedder.embed_query(q_text)
            t1 = time.perf_counter()
            enc_ms.append((t1 - t0) * 1000.0)

            # Stage 2: Qdrant Search
            hits = retriever.vector_store.search_hybrid(dense_q, sparse_q, limit=depth)
            t2 = time.perf_counter()
            search_ms.append((t2 - t1) * 1000.0)

            # Stage 3: FP32 / 192 Rerank
            cands = [point_to_dict(p) for p in hits]
            _ = retriever.reranker.rerank(q_text, cands, top_k=min(20, depth), max_chunks_per_job=100)
            t3 = time.perf_counter()
            rerank_ms.append((t3 - t2) * 1000.0)

            total_elapsed = (t3 - t_start) * 1000.0
            lats_ms.append(total_elapsed)

        p50 = float(np.percentile(lats_ms, 50))
        p95 = float(np.percentile(lats_ms, 95))
        mean_enc = float(np.mean(enc_ms))
        mean_search = float(np.mean(search_ms))
        mean_rerank = float(np.mean(rerank_ms))
        mean_total = float(np.mean(lats_ms))

        logger.info(
            "Depth %d: p50=%.1f ms, p95=%.1f ms (Stages: enc=%.1fms, search=%.1fms, rerank=%.1fms)",
            depth, p50, p95, mean_enc, mean_search, mean_rerank
        )

        results[f"depth_{depth}"] = {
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
        }

    OUT_LATENCY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_LATENCY_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved depth latencies to %s", OUT_LATENCY_PATH)


if __name__ == "__main__":
    main()
