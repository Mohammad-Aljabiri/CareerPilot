"""Thin package entrypoint delegating benchmark execution to eval/."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class CareerPilotEvaluator:
    """Facade for running CareerPilot's staged retrieval evaluation suite."""

    def run_from_cache(
        self,
        candidates_path: Path | None = None,
        latencies_path: Path | None = None,
        results_json_path: Path | None = None,
        results_md_path: Path | None = None,
    ) -> dict[str, Any]:
        """Compute evaluation metrics from cached candidates and latencies and render report."""
        from eval.pipeline import (
            CANDIDATES_CACHE_PATH,
            LATENCIES_CACHE_PATH,
            RESULTS_JSON_PATH,
            RESULTS_MD_PATH,
            stage_compute_metrics,
        )
        from eval.report import stage_render_report

        c_path = candidates_path or CANDIDATES_CACHE_PATH
        l_path = latencies_path or LATENCIES_CACHE_PATH
        j_path = results_json_path or RESULTS_JSON_PATH
        m_path = results_md_path or RESULTS_MD_PATH

        results = stage_compute_metrics(
            candidates_path=c_path,
            latencies_path=l_path,
            results_json_path=j_path,
        )
        stage_render_report(j_path, m_path)
        return results
