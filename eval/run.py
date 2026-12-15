"""Single CLI entrypoint for the CareerPilot retrieval evaluation suite."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.cv_benchmark import (
    CV_BENCHMARK_CACHE_PATH,
    SYNTHETIC_CVS_PATH,
    stage_run_cv_benchmark,
)
from eval.pipeline import (
    CANDIDATES_CACHE_PATH,
    LATENCIES_CACHE_PATH,
    RESULTS_JSON_PATH,
    RESULTS_MD_PATH,
    stage_collect_candidates,
    stage_compute_metrics,
    stage_measure_latencies,
)
from eval.report import stage_render_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval.run")

STAGES_ORDER = ("collect", "latency", "metrics", "cv-eval", "report")


def _flatten_numeric(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("timestamp", "collected_at_utc", "measured_at_utc"):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_numeric(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.update(_flatten_numeric(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, (int, float, bool)):
        out[prefix] = obj
    return out


def check_determinism() -> bool:
    """Run metrics computation twice and assert every numeric metric matches identically."""
    logger.info("Running determinism check (2 runs from cached candidates & latencies)...")
    run1 = stage_compute_metrics(
        candidates_path=CANDIDATES_CACHE_PATH,
        latencies_path=LATENCIES_CACHE_PATH,
        results_json_path=RESULTS_JSON_PATH,
    )
    run2 = stage_compute_metrics(
        candidates_path=CANDIDATES_CACHE_PATH,
        latencies_path=LATENCIES_CACHE_PATH,
        results_json_path=RESULTS_JSON_PATH,
    )
    flat1 = _flatten_numeric(run1)
    flat2 = _flatten_numeric(run2)
    diffs = [
        k for k in sorted(set(flat1) | set(flat2))
        if flat1.get(k) != flat2.get(k)
    ]
    if diffs:
        logger.error("Determinism check FAILED on %d keys: %s", len(diffs), diffs[:10])
        return False
    logger.info("Determinism check PASSED: %d / %d metrics identical across two runs.", len(flat1), len(flat1))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CareerPilot retrieval evaluation pipeline in clear stages."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=[*STAGES_ORDER, "all", "from-cache"],
        default=["all"],
        help="Stages to run: all, from-cache (metrics + report), or individual stage names.",
    )
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="Run metrics stage twice and verify identical outputs.",
    )
    parser.add_argument(
        "--no-cv-reranker",
        action="store_true",
        help="Run cv-eval stage without BGEReranker (ablation mode).",
    )
    parser.add_argument(
        "--cv-ablate",
        action="store_true",
        help="Include without-reranker ablation in cv-eval stage.",
    )
    args = parser.parse_args()

    selected: list[str] = []
    if "all" in args.stages:
        selected = list(STAGES_ORDER)
    elif "from-cache" in args.stages:
        selected = ["metrics", "report"]
    else:
        for st in STAGES_ORDER:
            if st in args.stages:
                selected.append(st)

    for stage in selected:
        logger.info("=== Running stage: %s ===", stage)
        if stage == "collect":
            stage_collect_candidates(CANDIDATES_CACHE_PATH)
        elif stage == "latency":
            stage_measure_latencies(LATENCIES_CACHE_PATH)
        elif stage == "metrics":
            stage_compute_metrics(CANDIDATES_CACHE_PATH, LATENCIES_CACHE_PATH, RESULTS_JSON_PATH)
        elif stage == "cv-eval":
            stage_run_cv_benchmark(
                cvs_path=SYNTHETIC_CVS_PATH,
                cache_path=CV_BENCHMARK_CACHE_PATH,
                results_json_path=RESULTS_JSON_PATH,
                use_reranker=not args.no_cv_reranker,
                include_ablation=args.cv_ablate,
            )
        elif stage == "report":
            stage_render_report(RESULTS_JSON_PATH, RESULTS_MD_PATH)

    if args.check_determinism:
        if not check_determinism():
            sys.exit(1)
        stage_render_report(RESULTS_JSON_PATH, RESULTS_MD_PATH)


if __name__ == "__main__":
    main()
