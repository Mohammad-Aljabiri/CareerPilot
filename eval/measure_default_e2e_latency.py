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
    latencies = []
    stage_breakdowns = []

    for idx, q in enumerate(queries, start=1):
        q_text = q["query"]

        t0 = time.perf_counter()
        # End-to-end retrieve call (encoding + Qdrant hybrid RRF + cross-encoder rerank + formatting)
        resp = retriever.retrieve(q_text)
        total_ms = (time.perf_counter() - t0) * 1000.0

        latencies.append(total_ms)
        if idx % 15 == 0:
            logger.info("Progress: [%d/%d] last latency: %.1f ms", idx, len(queries), total_ms)

    p50, p95 = compute_latency_percentiles(latencies)
    mean_lat = sum(latencies) / len(latencies)

    results = {
        "configuration": "Production App Default (FP32, max_len=192, depth=15, top_k=5)",
        "total_queries": len(queries),
        "mean_latency_ms": round(mean_lat, 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "min_latency_ms": round(min(latencies), 2),
        "max_latency_ms": round(max(latencies), 2),
        "reranker_device": retriever.reranker.device,
        "reranker_dtype": retriever.reranker.dtype,
        "reranker_max_length": retriever.reranker.max_length,
        "prefetch_limit": retriever.default_prefetch_limit,
        "top_k": retriever.default_top_k,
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
