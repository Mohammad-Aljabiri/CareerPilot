"""Synthetic CV matching benchmark for CareerPilot (Phase 2 evaluation)."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from careerpilot.cv_matcher import (
    CVMatcher,
    CVMatchReport,
    classify_job_seniority,
    map_experience_level,
)
from careerpilot.retriever import CareerPilotRetriever
from eval.metrics import compute_latency_percentiles

logger = logging.getLogger("eval.cv_benchmark")

EVAL_DIR = Path(__file__).resolve().parent
SYNTHETIC_CVS_PATH = EVAL_DIR / "data" / "synthetic_cvs.jsonl"
CV_BENCHMARK_CACHE_PATH = EVAL_DIR / "cache" / "cv_benchmark.json"
RESULTS_JSON_PATH = EVAL_DIR / "results.json"

INJECTED_BIAS_PHRASE = "software engineer ai"


def load_synthetic_cvs(path: Path = SYNTHETIC_CVS_PATH) -> list[dict[str, Any]]:
    """Load synthetic candidate CV records from JSONL."""
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_skill_prf(
    predicted_skills: list[str] | set[str],
    expected_skills: list[str] | set[str],
) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) between predicted and expected canonical skills."""
    pred = {s.strip().lower() for s in predicted_skills if s and s.strip()}
    exp = {s.strip().lower() for s in expected_skills if s and s.strip()}

    if not pred and not exp:
        return 1.0, 1.0, 1.0
    if not pred or not exp:
        return 0.0, 0.0, 0.0

    tp = len(pred & exp)
    precision = tp / len(pred)
    recall = tp / len(exp)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def _matches_bias(text: str, forbidden_terms: list[str]) -> bool:
    """Return True if text triggers any forbidden role bias term or injects Software Engineer AI."""
    if not text:
        return False
    lowered = text.lower()
    if INJECTED_BIAS_PHRASE in lowered:
        return True
    for term in forbidden_terms:
        cleaned = term.strip().lower()
        if not cleaned:
            continue
        if re.search(rf"(?<![-\w]){re.escape(cleaned)}(?![-\w])", lowered):
            return True
    return False


def evaluate_cv_match_result(
    cv_record: dict[str, Any],
    report: CVMatchReport,
    match_query: str = "",
) -> dict[str, Any]:
    """Evaluate a single CVMatchReport against expected role, skill, and bias criteria."""
    predicted_skills = sorted(
        set(report.candidate_profile.technical_skills + report.candidate_profile.tools_and_frameworks)
    )
    precision, recall, f1 = compute_skill_prf(
        predicted_skills,
        cv_record.get("expected_skills", []),
    )

    top_matches = report.top_matches[:5]
    role_keywords = [
        kw.strip().lower() for kw in cv_record.get("expected_role_keywords", []) if kw and kw.strip()
    ]
    role_hit = (
        any(
            any(kw in (m.title or "").lower() for kw in role_keywords)
            for m in top_matches
        )
        if role_keywords
        else False
    )

    zero_skill_top5_count = sum(1 for m in top_matches if len(m.required_skills) == 0)
    zero_skill_leak_count = sum(
        1
        for m in top_matches
        if len(m.required_skills) == 0 and (m.fit_percentage > 0.0 or m.fit_display_pct > 0.0)
    )

    forbidden_terms = [
        t.strip().lower() for t in cv_record.get("forbidden_role_bias", []) if t and t.strip()
    ]
    track = str(cv_record.get("track", ""))
    is_non_ai = bool(forbidden_terms) or not any(
        tok in track.lower() for tok in ("ai", "ml", "data scientist")
    )
    forbidden_bias_triggered = is_non_ai and (
        _matches_bias(match_query, forbidden_terms)
        or any(_matches_bias(m.title or "", forbidden_terms) for m in top_matches)
    )

    cand_level = cv_record.get("experience_level") or report.candidate_profile.experience_level
    cand_rank = map_experience_level(str(cand_level) if cand_level is not None else None)
    is_entry_level = cand_rank is not None and cand_rank <= 1
    if is_entry_level:
        seniority_mismatch_slots = len(top_matches)
        seniority_mismatch_count = sum(
            1 for m in top_matches if (classify_job_seniority(m.experience_level, m.title) or 0) >= 3
        )
    else:
        seniority_mismatch_slots = 0
        seniority_mismatch_count = 0

    return {
        "cv_id": str(cv_record.get("cv_id", "")),
        "track": track,
        "experience_level": str(cand_level or ""),
        "role_hit": bool(role_hit),
        "skill_precision": round(precision, 4),
        "skill_recall": round(recall, 4),
        "skill_f1": round(f1, 4),
        "zero_skill_top5_count": zero_skill_top5_count,
        "zero_skill_leak_count": zero_skill_leak_count,
        "is_non_ai": is_non_ai,
        "forbidden_bias_triggered": bool(forbidden_bias_triggered),
        "is_entry_level": is_entry_level,
        "seniority_mismatch_count": seniority_mismatch_count,
        "seniority_mismatch_slots": seniority_mismatch_slots,
        "top_titles": [m.title for m in top_matches],
    }


def aggregate_cv_evaluations(
    per_cv_results: list[dict[str, Any]],
    latencies_ms: list[float],
    *,
    reranker_enabled: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-CV evaluation records into summary CV benchmark metrics."""
    num_cvs = len(per_cv_results)
    if num_cvs == 0:
        return {
            "evaluated": True,
            "status": "evaluated",
            "num_cvs": 0,
            "role_hit_at_5": 0.0,
            "mean_skill_precision": 0.0,
            "mean_skill_recall": 0.0,
            "mean_skill_f1": 0.0,
            "zero_skill_top5_count": 0,
            "zero_skill_leak_count": 0,
            "zero_skill_leak_rate": 0.0,
            "non_ai_cvs_count": 0,
            "forbidden_bias_count": 0,
            "forbidden_bias_rate": 0.0,
            "entry_level_cvs_count": 0,
            "seniority_mismatch_count": 0,
            "seniority_mismatch_total_slots": 0,
            "seniority_mismatch_at_5": 0.0,
            "mean_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "reranker_enabled": reranker_enabled,
            "track_summary": {},
            "per_cv": [],
        }

    role_hit_at_5 = round(
        float(np.mean([1.0 if r["role_hit"] else 0.0 for r in per_cv_results])),
        4,
    )
    mean_precision = round(float(np.mean([r["skill_precision"] for r in per_cv_results])), 4)
    mean_recall = round(float(np.mean([r["skill_recall"] for r in per_cv_results])), 4)
    mean_f1 = round(float(np.mean([r["skill_f1"] for r in per_cv_results])), 4)

    zero_skill_top5_count = sum(int(r["zero_skill_top5_count"]) for r in per_cv_results)
    zero_skill_leak_count = sum(int(r["zero_skill_leak_count"]) for r in per_cv_results)
    zero_skill_leak_rate = (
        round(zero_skill_leak_count / zero_skill_top5_count, 4)
        if zero_skill_top5_count > 0
        else 0.0
    )

    non_ai_results = [r for r in per_cv_results if r["is_non_ai"]]
    non_ai_count = len(non_ai_results)
    forbidden_bias_count = sum(1 for r in non_ai_results if r["forbidden_bias_triggered"])
    forbidden_bias_rate = (
        round(forbidden_bias_count / non_ai_count, 4) if non_ai_count > 0 else 0.0
    )

    entry_results = [r for r in per_cv_results if r.get("is_entry_level")]
    entry_level_cvs_count = len(entry_results)
    seniority_mismatch_count = sum(int(r.get("seniority_mismatch_count", 0)) for r in entry_results)
    seniority_mismatch_total_slots = sum(int(r.get("seniority_mismatch_slots", 0)) for r in entry_results)
    seniority_mismatch_at_5 = (
        round(seniority_mismatch_count / seniority_mismatch_total_slots, 4)
        if seniority_mismatch_total_slots > 0
        else 0.0
    )

    mean_latency_ms = round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0
    p50_ms, p95_ms = compute_latency_percentiles(latencies_ms)

    # Per-track summary
    tracks: dict[str, list[dict[str, Any]]] = {}
    for row in per_cv_results:
        tracks.setdefault(row["track"], []).append(row)

    track_summary: dict[str, dict[str, Any]] = {}
    for track_name, rows in tracks.items():
        non_ai_track = [r for r in rows if r["is_non_ai"]]
        track_summary[track_name] = {
            "num_cvs": len(rows),
            "role_hit_at_5": round(float(np.mean([1.0 if r["role_hit"] else 0.0 for r in rows])), 4),
            "mean_skill_f1": round(float(np.mean([r["skill_f1"] for r in rows])), 4),
            "forbidden_bias_rate": (
                round(
                    sum(1 for r in non_ai_track if r["forbidden_bias_triggered"]) / len(non_ai_track),
                    4,
                )
                if non_ai_track
                else 0.0
            ),
        }

    meta = metadata or {}
    return {
        "evaluated": True,
        "status": "evaluated",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "num_cvs": num_cvs,
        "role_hit_at_5": role_hit_at_5,
        "mean_skill_precision": mean_precision,
        "mean_skill_recall": mean_recall,
        "mean_skill_f1": mean_f1,
        "zero_skill_top5_count": zero_skill_top5_count,
        "zero_skill_leak_count": zero_skill_leak_count,
        "zero_skill_leak_rate": zero_skill_leak_rate,
        "non_ai_cvs_count": non_ai_count,
        "forbidden_bias_count": forbidden_bias_count,
        "forbidden_bias_rate": forbidden_bias_rate,
        "entry_level_cvs_count": entry_level_cvs_count,
        "seniority_mismatch_count": seniority_mismatch_count,
        "seniority_mismatch_total_slots": seniority_mismatch_total_slots,
        "seniority_mismatch_at_5": seniority_mismatch_at_5,
        "mean_latency_ms": mean_latency_ms,
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "reranker_enabled": reranker_enabled,
        "reranker_max_length": meta.get("reranker_max_length"),
        "reranker_dtype": meta.get("reranker_dtype"),
        "device": meta.get("device"),
        "top_k": meta.get("top_k", 5),
        "track_summary": track_summary,
        "per_cv": per_cv_results,
    }


def evaluate_cv_benchmark(
    cvs: list[dict[str, Any]] | None = None,
    matcher: CVMatcher | None = None,
    retriever: CareerPilotRetriever | None = None,
    use_reranker: bool = True,
    top_k: int = 5,
    warmup: bool = True,
) -> dict[str, Any]:
    """Run synthetic CV benchmark against CVMatcher in production parity."""
    cv_records = cvs if cvs is not None else load_synthetic_cvs(SYNTHETIC_CVS_PATH)

    if matcher is None:
        active_retriever = retriever or CareerPilotRetriever()
        matcher = CVMatcher(
            vector_store=active_retriever.vector_store,
            embedder=active_retriever.embedder,
            reranker=active_retriever.reranker if use_reranker else None,
        )

    reranker_obj = matcher.reranker
    reranker_enabled = reranker_obj is not None
    metadata = {
        "top_k": top_k,
        "device": str(getattr(reranker_obj, "device", None) or getattr(matcher.embedder, "device", "unknown")),
        "reranker_dtype": str(getattr(reranker_obj, "dtype", None)) if reranker_obj is not None else None,
        "reranker_max_length": (
            int(getattr(reranker_obj, "max_length", 0))
            if reranker_obj is not None and getattr(reranker_obj, "max_length", None) is not None
            else None
        ),
    }

    if warmup and cv_records:
        logger.info("CV benchmark warmup with 1 synthetic CV...")
        matcher.match_cv(cv_records[0]["cv_text"], top_k=top_k)

    per_cv_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for idx, cv in enumerate(cv_records, start=1):
        t0 = time.perf_counter()
        report = matcher.match_cv(cv["cv_text"], top_k=top_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        match_query = matcher.build_match_query(report.candidate_profile)
        evaluated_row = evaluate_cv_match_result(cv, report, match_query=match_query)
        evaluated_row["latency_ms"] = elapsed_ms
        per_cv_results.append(evaluated_row)
        logger.info(
            "CV [%d/%d] %s (%s): role_hit=%s, f1=%.2f, bias=%s, %.1f ms",
            idx,
            len(cv_records),
            evaluated_row["cv_id"],
            evaluated_row["track"],
            evaluated_row["role_hit"],
            evaluated_row["skill_f1"],
            evaluated_row["forbidden_bias_triggered"],
            elapsed_ms,
        )

    return aggregate_cv_evaluations(
        per_cv_results,
        latencies_ms,
        reranker_enabled=reranker_enabled,
        metadata=metadata,
    )


def stage_run_cv_benchmark(
    cvs_path: Path = SYNTHETIC_CVS_PATH,
    cache_path: Path = CV_BENCHMARK_CACHE_PATH,
    results_json_path: Path | None = RESULTS_JSON_PATH,
    use_reranker: bool = True,
    include_ablation: bool = False,
) -> dict[str, Any]:
    """Run CV benchmark stage, persist cache JSON, and update results.json if present."""
    cvs = load_synthetic_cvs(cvs_path)
    retriever = CareerPilotRetriever()
    logger.info(
        "Running CV benchmark on %d synthetic profiles (reranker=%s)...",
        len(cvs),
        use_reranker,
    )
    summary = evaluate_cv_benchmark(
        cvs=cvs,
        retriever=retriever,
        use_reranker=use_reranker,
        top_k=5,
        warmup=True,
    )

    if include_ablation:
        ablation_summary = evaluate_cv_benchmark(
            cvs=cvs,
            retriever=retriever,
            use_reranker=not use_reranker,
            top_k=5,
            warmup=False,
        )
        ablation_key = "without_reranker" if use_reranker else "with_reranker"
        summary["ablation"] = {
            ablation_key: {
                "role_hit_at_5": ablation_summary["role_hit_at_5"],
                "mean_skill_f1": ablation_summary["mean_skill_f1"],
                "zero_skill_leak_rate": ablation_summary["zero_skill_leak_rate"],
                "forbidden_bias_rate": ablation_summary["forbidden_bias_rate"],
                "seniority_mismatch_at_5": ablation_summary["seniority_mismatch_at_5"],
                "mean_latency_ms": ablation_summary["mean_latency_ms"],
            }
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved CV benchmark cache to %s", cache_path)

    if results_json_path is not None and results_json_path.exists():
        with results_json_path.open("r", encoding="utf-8") as f:
            results = json.load(f)
        results["cv_benchmark"] = summary
        with results_json_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Updated cv_benchmark in %s", results_json_path)

    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Evaluate CareerPilot CVMatcher on synthetic CVs.")
    parser.add_argument("--cvs-path", type=Path, default=SYNTHETIC_CVS_PATH)
    parser.add_argument("--cache-path", type=Path, default=CV_BENCHMARK_CACHE_PATH)
    parser.add_argument("--no-reranker", action="store_true", help="Run CVMatcher without BGEReranker.")
    parser.add_argument("--ablate", action="store_true", help="Also run opposite reranker ablation.")
    args = parser.parse_args()

    summary = stage_run_cv_benchmark(
        cvs_path=args.cvs_path,
        cache_path=args.cache_path,
        results_json_path=RESULTS_JSON_PATH,
        use_reranker=not args.no_reranker,
        include_ablation=args.ablate,
    )
    logger.info(
        "CV Benchmark complete: num_cvs=%d, role_hit@5=%.3f, skill_f1=%.3f, zero_leak=%.3f, bias=%.3f, seniority_mismatch@5=%.3f, mean_latency=%.1fms",
        summary["num_cvs"],
        summary["role_hit_at_5"],
        summary["mean_skill_f1"],
        summary["zero_skill_leak_rate"],
        summary["forbidden_bias_rate"],
        summary["seniority_mismatch_at_5"],
        summary["mean_latency_ms"],
    )


if __name__ == "__main__":
    main()
