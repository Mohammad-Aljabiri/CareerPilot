"""Generate eval/results.md strictly from eval/results.json with zero hardcoded numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SYSTEM_DISPLAY = {
    "dense_only": "Dense-only (BGE-M3 Dense)",
    "sparse_only": "Sparse-only (BGE-M3 Lexical)",
    "hybrid_rrf": "Hybrid RRF (Dense + Sparse Fusion)",
    "hybrid_reranker": "Hybrid + Reranker (Cross-Encoder)",
}

PAIRED_DISPLAY = {
    "reranker_vs_hybrid_rrf": "Hybrid+Reranker vs. Hybrid RRF",
    "reranker_vs_sparse_only": "Hybrid+Reranker vs. Sparse-only",
    "hybrid_rrf_vs_sparse_only": "Hybrid RRF vs. Sparse-only",
    "hybrid_rrf_vs_dense_only": "Hybrid RRF vs. Dense-only",
}


def _md_table(headers: list[str], rows: list[list[str]], right_align_from: int = 1) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_parts = []
    for i, w in enumerate(widths):
        if i >= right_align_from:
            sep_parts.append("-" * max(1, w - 1) + ":")
        else:
            sep_parts.append(":" + "-" * max(1, w - 1))
    sep_line = "| " + " | ".join(sep_parts) + " |"
    data_lines = [
        "| "
        + " | ".join(
            cell.rjust(widths[i]) if i >= right_align_from else cell.ljust(widths[i])
            for i, cell in enumerate(row)
        )
        + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + data_lines)


def render_results_markdown(results: dict[str, Any]) -> str:
    """Render full benchmark Markdown report solely from a results.json dict."""
    idx_meta = results["index_metadata"]
    judge = results["judge_provenance"]
    agreement = judge.get("inter_judge_agreement", {})
    lat_meta = results["latency_metadata"]
    live = results["live_pipeline"]
    live_cfg = live["config"]
    live_lat = live["latency"]
    live_sl = live_lat.get("stage_latency", {})

    lines: list[str] = []
    lines.append("# CareerPilot: Retrieval Architecture Evaluation Report\n")
    lines.append(f"- **Run Timestamp**: {results['timestamp']}")
    lines.append(f"- **Git Commit**: `{results['git_commit']}`")
    lines.append(
        f"- **Vector Index**: `{idx_meta['collection_name']}` ({idx_meta['qdrant_mode']} mode, "
        f"{idx_meta['indexed_chunks']:,} indexed chunks)"
    )
    lines.append(
        f"- **Queries**: {results['total_queries']} total "
        f"({results['easy_queries']} Easy, {results['hard_queries']} Hard)"
    )
    lines.append(
        f"- **Strict Query Rule**: {results['strict_queries_evaluated']} queries with >=1 score-2 target; "
        f"{len(results['excluded_zero_strict_queries'])} zero-strict queries excluded from strict metrics "
        f"({', '.join(f'`{q}`' for q in results['excluded_zero_strict_queries'])})"
    )
    lines.append(f"- **Label Provenance**: {results['label_validation']}")
    if agreement:
        lines.append(
            f"- **Judge Consistency Audit**: {agreement['sample_size']} pairs (seed {agreement['seed']}), "
            f"`{agreement['original_judge']}` vs `{agreement['extended_judge']}` -> "
            f"{agreement['exact_agreement_pct']:.2f}% exact agreement, "
            f"quadratic weighted kappa = {agreement['quadratic_weighted_kappa']:.4f}"
        )
    lines.append(
        f"- **Ratings Reused**: {judge['total_ratings']:,} labels across {judge['unique_queries']} queries "
        f"({', '.join(judge['judge_models'])})"
    )
    lines.append(f"- **Default Retrieval Config**: `{results['default_retrieval_config']}`\n")

    # 1. Primary Live Pipeline (Job-level & Chunk-level)
    lines.append("## 1. Live Production Pipeline Evaluation (Job-Level Primary)\n")
    lines.append(
        f"Evaluated end-to-end with `top_k={live_cfg['top_k']}`, `prefetch_limit={live_cfg['prefetch_limit']}`, "
        f"`max_chunks_per_job={live_cfg['max_chunks_per_job']}`, `{live_cfg['reranker_dtype']}`, "
        f"`max_length={live_cfg['reranker_max_length']}`.\n"
    )
    live_rows: list[list[str]] = []
    for split_key, split_label in (("combined", "Combined"), ("easy", "Easy"), ("hard", "Hard")):
        sp = live["splits"][split_key]
        n_tot = sp["total_queries"]
        n_str = sp["strict_queries"]
        for sys_key, sys_label in (
            ("hybrid_rrf", "Hybrid RRF (Baseline)"),
            ("shipped_default", "**Hybrid + Reranker (Default)**"),
        ):
            j = sp[sys_key]["job_level"]
            c = sp[sys_key]["chunk_level"]
            ci_n = j["ci_95"]["ndcg_at_10"]
            ci_p5s = j["ci_95"]["p5_strict"]
            ci_p5l = j["ci_95"]["p5_lenient"]
            live_rows.append([
                f"{split_label} ({n_tot} / N_str={n_str})",
                sys_label,
                f"{j['ndcg_at_10']:.4f} [{ci_n[0]:.4f}, {ci_n[1]:.4f}]",
                f"{j['mean_p5_strict'] * 100:.1f}% [{ci_p5s[0]:.4f}, {ci_p5s[1]:.4f}]",
                f"{j['mean_p5_lenient'] * 100:.1f}% [{ci_p5l[0]:.4f}, {ci_p5l[1]:.4f}]",
                f"{j['unjudged_at_10'] * 100:.1f}%",
                f"{c['ndcg_at_10']:.4f}",
                f"{c['mean_p5_strict'] * 100:.1f}%",
            ])
    lines.append(
        _md_table(
            [
                "Split",
                "Pipeline",
                "Job nDCG@10 (95% CI)",
                "Job Strict P@5 (95% CI)",
                "Job Lenient P@5 (95% CI)",
                "Job Unjudged@10",
                "Chunk nDCG@10",
                "Chunk Strict P@5",
            ],
            live_rows,
            right_align_from=2,
        )
    )
    lines.append("")
    lines.append("### Live Pipeline Paired Bootstrap Tests (10,000 resamples, seed 42)\n")
    for split_key, split_label in (("combined", "Combined"), ("easy", "Easy"), ("hard", "Hard")):
        pt_j = live["splits"][split_key]["paired_bootstrap_test"]["job_level"]
        parts = []
        for mk, label in (
            ("ndcg_at_10", "Job nDCG@10"),
            ("p5_strict", "Job Strict P@5"),
            ("p5_lenient", "Job Lenient P@5"),
        ):
            r = pt_j[mk]
            sig = "sig" if r["statistically_significant"] else "ns"
            parts.append(
                f"{label}: {r['delta_mean']:+.4f} [{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}] "
                f"(p={r['p_value']:.4f}, {sig}, N={r['n_queries']})"
            )
        lines.append(f"- **{split_label}**: " + "; ".join(parts))
    lines.append("")

    # 2. Secondary Chunk-Level Ablation across Splits
    lines.append("## 2. Chunk-Level Architecture Ablation\n")
    for split_key, split_label in (("combined", "Combined"), ("easy", "Easy"), ("hard", "Hard")):
        sp = results["splits"][split_key]
        lines.append(
            f"### {split_label} Split (N={sp['total_queries']}, N_strict={sp['strict_queries_evaluated']})\n"
        )
        rows = []
        for s in sp["ablation_table"]:
            ci_n = s["ci_95"]["ndcg_at_10"]
            lat_p50 = f"{s['p50_latency_ms']:.1f}" if split_key == "combined" else "—"
            lat_p95 = f"{s['p95_latency_ms']:.1f}" if split_key == "combined" else "—"
            rows.append([
                SYSTEM_DISPLAY.get(s["system_name"], s["system_name"]),
                f"{s['mean_p5_lenient'] * 100:.1f}% / {s['mean_p5_strict'] * 100:.1f}%",
                f"{s['mean_ndcg_at_5']:.4f}",
                f"{s['ndcg_at_10']:.4f} [{ci_n[0]:.3f}, {ci_n[1]:.3f}]",
                f"{s['mean_mrr_strict']:.4f}",
                f"{s['mean_recall_at_20_strict'] * 100:.1f}%",
                f"{s['unjudged_at_10'] * 100:.1f}%",
                lat_p50,
                lat_p95,
            ])
        lines.append(
            _md_table(
                [
                    "System",
                    "P@5 (Len / Str)",
                    "nDCG@5",
                    "nDCG@10 (95% CI)",
                    "Strict MRR",
                    "Recall@20 (Str)",
                    "Unjudged@10",
                    "p50 (ms)",
                    "p95 (ms)",
                ],
                rows,
                right_align_from=1,
            )
        )
        lines.append("")

    # Paired bootstrap table for combined
    lines.append("### Paired Bootstrap Tests (Combined Split)\n")
    p_rows = []
    for comp_key, comp_label in PAIRED_DISPLAY.items():
        comp = results["paired_tests"][comp_key]
        for m_key, m_label in (("ndcg_at_10", "nDCG@10"), ("mrr_strict", "Strict MRR"), ("p5_strict", "Strict P@5")):
            r = comp[m_key]
            p_rows.append([
                comp_label,
                m_label,
                f"{r['delta_mean']:+.4f}",
                f"[{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}]",
                f"{r['p_value']:.4f}",
                "Yes" if r["statistically_significant"] else "No",
                str(r["n_queries"]),
            ])
    lines.append(
        _md_table(
            ["Comparison", "Metric", "Delta", "95% CI", "p-value", "Significant", "N"],
            p_rows,
            right_align_from=2,
        )
    )
    lines.append("")

    # 3. Measured End-to-End Latency Breakdown
    lines.append("## 3. Measured End-to-End Latency Breakdown\n")
    lines.append(
        f"Measured on `{lat_meta['device']}` (`{lat_meta['dtype']}`, `max_length={lat_meta['max_length']}`, "
        f"{lat_meta['warmup_queries']} warmup queries, {lat_meta['total_queries']} timed queries):\n"
    )
    lines.append(f"- **Encoding**: {live_sl.get('encoding_ms', 0.0):.2f} ms")
    lines.append(f"- **Qdrant Search**: {live_sl.get('search_ms', 0.0):.2f} ms")
    lines.append(f"- **Reranking**: {live_sl.get('rerank_ms', 0.0):.2f} ms")
    lines.append(
        f"- **Total**: mean {live_lat['mean_latency_ms']:.2f} ms "
        f"(p50 = {live_lat['p50_latency_ms']:.2f} ms, p95 = {live_lat['p95_latency_ms']:.2f} ms)\n"
    )

    # 4. Extra Ablations
    extra = results["extra_ablations"]
    lines.append("## 4. Extra Ablations\n")

    lines.append("### 4.1 RRF Sparse:Dense Weighting\n")
    rrf_rows = []
    for key in ("rrf_weight_1_1", "rrf_weight_2_1", "rrf_weight_3_1"):
        r = extra["rrf_weighting"][key]
        rrf_rows.append([
            r["description"],
            f"{r['ndcg_at_10']:.4f}",
            f"{r['mrr_strict']:.4f}",
            f"{r['p5_strict'] * 100:.1f}%",
            f"{r['unjudged_at_10'] * 100:.1f}%",
            f"{r['p50_latency_ms']:.1f}",
            f"{r['p95_latency_ms']:.1f}",
        ])
    lines.append(
        _md_table(
            ["Configuration", "nDCG@10", "Strict MRR", "Strict P@5", "Unjudged@10", "p50 (ms)", "p95 (ms)"],
            rrf_rows,
            right_align_from=1,
        )
    )
    lines.append("")

    lines.append("### 4.2 Reranker Candidate Depth (10 / 15 / 20 / 50)\n")
    depth_rows = []
    for split_key, split_label in (("combined", "Combined"), ("easy", "Easy"), ("hard", "Hard")):
        sd = extra["depth_ablation_by_split"][split_key]
        for d in (10, 15, 20, 50):
            row = sd[f"depth_{d}"]
            depth_rows.append([
                split_label,
                f"Depth {row['depth']}",
                f"{row['total_queries']} / {row['strict_queries_evaluated']}",
                f"{row['ndcg_at_5']:.4f}",
                f"{row['ndcg_at_10']:.4f}",
                f"{row['mrr_strict']:.4f}",
                f"{row['p5_strict'] * 100:.1f}%",
                f"{row['unjudged_at_10'] * 100:.1f}%",
                f"{row['p50_latency_ms']:.1f}" if split_key == "combined" else "—",
                f"{row['p95_latency_ms']:.1f}" if split_key == "combined" else "—",
            ])
    lines.append(
        _md_table(
            [
                "Split",
                "Depth",
                "N / N_str",
                "nDCG@5",
                "nDCG@10",
                "Strict MRR",
                "Strict P@5",
                "Unjudged@10",
                "p50 (ms)",
                "p95 (ms)",
            ],
            depth_rows,
            right_align_from=2,
        )
    )
    lines.append("")

    lines.append("### 4.3 First-Stage Retriever Comparison (Rerank Depth 15)\n")
    fs_rows = [
        [
            it["description"],
            f"{it['ndcg_at_10']:.4f}",
            f"{it['mrr_strict']:.4f}",
            f"{it['p5_strict'] * 100:.1f}%",
            f"{it['unjudged_at_10'] * 100:.1f}%",
        ]
        for it in extra["first_stage_ablation"]
    ]
    lines.append(
        _md_table(
            ["Pipeline", "nDCG@10", "Strict MRR", "Strict P@5", "Unjudged@10"],
            fs_rows,
            right_align_from=1,
        )
    )
    lines.append("")

    # 5. CV Benchmark Status
    lines.append("## 5. CV Matching Evaluation Status\n")
    cv = results["cv_benchmark"]
    lines.append(f"- **Status**: `{cv['status']}`")
    lines.append(f"- **Note**: {cv['note']}\n")

    return "\n".join(lines)


def stage_render_report(
    results_json_path: Path,
    results_md_path: Path,
) -> Path:
    """Read results.json and write results.md."""
    with results_json_path.open("r", encoding="utf-8") as f:
        results = json.load(f)
    markdown = render_results_markdown(results)
    with results_md_path.open("w", encoding="utf-8") as f:
        f.write(markdown)
    return results_md_path
