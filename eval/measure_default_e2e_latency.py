import json
import logging
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from careerpilot.evaluator import compute_latency_percentiles
from careerpilot.retriever import CareerPilotRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e_latency")


def measure_e2e():
    queries_easy = ROOT_DIR / "eval" / "queries.jsonl"
    queries_hard = ROOT_DIR / "eval" / "queries_hard.jsonl"

    queries = []
    with queries_easy.open("r", encoding="utf-8") as f:
        queries.extend([json.loads(line) for line in f if line.strip()])
    with queries_hard.open("r", encoding="utf-8") as f:
        queries.extend([json.loads(line) for line in f if line.strip()])

    logger.info("Loaded %d queries for E2E benchmark.", len(queries))

    # Initialize production retriever with app defaults (FP32, max_len=192, prefetch_limit=15, top_k=5)
    retriever = CareerPilotRetriever()
    logger.info(
        "Retriever initialized: reranker device=%s, dtype=%s, max_length=%d, prefetch_limit=%d, top_k=%d",
        retriever.reranker.device,
        retriever.reranker.dtype,
        retriever.reranker.max_length,
        retriever.default_prefetch_limit,
        retriever.default_top_k,
    )

    # Warmup
    warmup_queries = [
        "senior backend engineer distributed systems python",
        "machine learning engineer pytorch model deployment",
        "devops cloud architect kubernetes terraform aws",
    ]
    logger.info("Executing %d warmup queries...", len(warmup_queries))
    for wq in warmup_queries:
        retriever.retrieve(wq)

    # Benchmark across all 90 queries
    logger.info("Measuring end-to-end latency across %d queries...", len(queries))
    query_records = []

    for idx, q in enumerate(queries, start=1):
        qid = str(q.get("query_id") or q.get("id"))
        q_text = q["query"]

        t_start = time.perf_counter()
        t0 = time.perf_counter()
        dense_q, sparse_q = retriever.embedder.embed_query(q_text)
        t1 = time.perf_counter()
        hits = retriever.vector_store.search_hybrid(dense_q, sparse_q, limit=15)
        t2 = time.perf_counter()
        from careerpilot.retriever import point_to_dict
        cands = [point_to_dict(p) for p in hits]
        _ = retriever.reranker.rerank(q_text, cands, top_k=5, max_chunks_per_job=100)
        t3 = time.perf_counter()

        total_ms = (t3 - t_start) * 1000.0
        enc_ms = (t1 - t0) * 1000.0
        search_ms = (t2 - t1) * 1000.0
        rerank_ms = (t3 - t2) * 1000.0

        query_records.append({
            "query_id": qid,
            "query": q_text,
            "encoding_ms": round(enc_ms, 2),
            "search_ms": round(search_time := search_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "total_ms": round(total_ms, 2),
        })

        if idx % 15 == 0:
            logger.info("Progress: [%d/%d] last latency: %.1f ms", idx, len(queries), total_ms)

    latencies = [r["total_ms"] for r in query_records]
    enc_list = [r["encoding_ms"] for r in query_records]
    search_list = [r["search_ms"] for r in query_records]
    rerank_list = [r["rerank_ms"] for r in query_records]

    import numpy as np
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    mean_lat = float(np.mean(latencies))
    mean_enc = float(np.mean(enc_list))
    mean_search = float(np.mean(search_list))
    mean_rerank = float(np.mean(rerank_list))

    results = {
        "configuration": "Production App Default (FP32, max_len=192, depth=15, top_k=5)",
        "total_queries": len(queries),
        "mean_latency_ms": round(mean_lat, 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "min_latency_ms": round(min(latencies), 2),
        "max_latency_ms": round(max(latencies), 2),
        "stage_latency": {
            "encoding_ms": round(mean_enc, 2),
            "search_ms": round(mean_search, 2),
            "rerank_ms": round(mean_rerank, 2),
            "total_ms": round(mean_lat, 2),
        },
        "reranker_device": retriever.reranker.device,
        "reranker_dtype": retriever.reranker.dtype,
        "reranker_max_length": retriever.reranker.max_length,
        "prefetch_limit": 15,
        "top_k": 5,
        "raw_timings": query_records,
    }

    out_path = ROOT_DIR / "eval" / "cache" / "default_e2e_latency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("E2E Measurement Complete!")
    logger.info("Result: p50 = %.2f ms, p95 = %.2f ms, mean = %.2f ms", p50, p95, mean_lat)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    measure_e2e()
