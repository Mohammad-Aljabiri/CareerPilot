"""Compute Judge vs. Human Agreement metrics for CareerPilot.

Evaluates:
- Exact Agreement Percentage
- Off-by-One Agreement Percentage
- Per-Class Agreement (Class 0, Class 1, Class 2)
- Cohen's Kappa (unweighted)
- Quadratic Weighted Kappa (ordinal)
- Pearson & Spearman Rank Correlation
- 3x3 Confusion Matrix (Judge vs Human: 0, 1, 2)

Supports joining blind annotations (eval/spot_check_blind.csv) with the ground truth key
(eval/spot_check_key.csv) on 'id', or evaluating a single combined CSV.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

BLIND_PATH = Path(__file__).resolve().parent / "spot_check_blind.csv"
KEY_PATH = Path(__file__).resolve().parent / "spot_check_key.csv"
LEGACY_SPOT_CHECK_PATH = Path(__file__).resolve().parent / "spot_check.csv"


def calculate_metrics(judge_scores: list[int], human_scores: list[int]) -> dict[str, Any]:
    n = len(judge_scores)
    if n == 0:
        return {}

    # Exact and off-by-one agreement
    exact = sum(1 for j, h in zip(judge_scores, human_scores) if j == h)
    off_by_one = sum(1 for j, h in zip(judge_scores, human_scores) if abs(j - h) <= 1)

    exact_pct = (exact / n) * 100.0
    off_by_one_pct = (off_by_one / n) * 100.0

    # 3x3 Confusion Matrix for scores {0, 1, 2}
    categories = [0, 1, 2]
    matrix = {j: {h: 0 for h in categories} for j in categories}
    for j, h in zip(judge_scores, human_scores):
        if j in matrix and h in matrix[j]:
            matrix[j][h] += 1

    # Marginals
    n_judge = {c: sum(matrix[c][h] for h in categories) for c in categories}
    n_human = {c: sum(matrix[j][c] for j in categories) for c in categories}

    p_judge = {c: n_judge[c] / n for c in categories}
    p_human = {c: n_human[c] / n for c in categories}

    # Per-class agreement: percentage of judge items in class c where human agreed
    per_class_agreement = {}
    for c in categories:
        if n_judge[c] > 0:
            per_class_agreement[c] = (matrix[c][c] / n_judge[c]) * 100.0
        else:
            per_class_agreement[c] = 0.0

    # Expected agreement for Cohen's Kappa
    p_e = sum(p_judge[c] * p_human[c] for c in categories)
    p_o = exact / n
    kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) != 0 else 1.0

    # Quadratic Weighted Kappa
    # Weight matrix: w_ij = (i - j)^2 / (max_val - min_val)^2 = (i - j)^2 / 4
    num_weighted = 0.0
    den_weighted = 0.0
    for j in categories:
        for h in categories:
            w = ((j - h) ** 2) / 4.0
            num_weighted += w * matrix[j][h]
            den_weighted += w * (p_judge[j] * p_human[h] * n)

    qw_kappa = 1.0 - (num_weighted / den_weighted) if den_weighted > 0 else 1.0

    # Pearson Correlation
    mean_j = sum(judge_scores) / n
    mean_h = sum(human_scores) / n

    cov = sum((j - mean_j) * (h - mean_h) for j, h in zip(judge_scores, human_scores))
    var_j = sum((j - mean_j) ** 2 for j in judge_scores)
    var_h = sum((h - mean_h) ** 2 for h in human_scores)

    denom = math.sqrt(var_j * var_h)
    pearson_r = cov / denom if denom > 0 else 0.0

    return {
        "n": n,
        "exact_agreement_pct": exact_pct,
        "off_by_one_pct": off_by_one_pct,
        "per_class_agreement": per_class_agreement,
        "cohens_kappa": kappa,
        "quadratic_weighted_kappa": qw_kappa,
        "pearson_r": pearson_r,
        "confusion_matrix": matrix,
    }


def load_labeled_pairs(
    blind_path: Path | None = None,
    key_path: Path | None = None,
    single_file_path: Path | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """Load pairs of (judge_score, human_score). Returns (pairs, total_candidates)."""
    # 1. If blind + key files provided / exist
    if blind_path and key_path and blind_path.exists() and key_path.exists():
        key_data: dict[str, int] = {}
        with key_path.open("r", encoding="utf-8") as kf:
            reader = csv.DictReader(kf)
            for r in reader:
                item_id = str(r.get("id", "")).strip()
                j_str = str(r.get("judge label", "")).strip()
                if item_id and j_str != "":
                    try:
                        key_data[item_id] = int(float(j_str))
                    except ValueError:
                        pass

        pairs: list[tuple[int, int]] = []
        total = 0
        with blind_path.open("r", encoding="utf-8") as bf:
            reader = csv.DictReader(bf)
            for r in reader:
                total += 1
                item_id = str(r.get("id", "")).strip()
                h_str = str(r.get("human_label", "")).strip()
                if item_id in key_data and h_str != "":
                    try:
                        h_val = int(float(h_str))
                        j_val = key_data[item_id]
                        if h_val in (0, 1, 2) and j_val in (0, 1, 2):
                            pairs.append((j_val, h_val))
                    except ValueError:
                        pass
        return pairs, total

    # 2. Single file fallback
    target_path = single_file_path or LEGACY_SPOT_CHECK_PATH
    if not target_path.exists():
        return [], 0

    pairs = []
    total = 0
    with target_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            total += 1
            h_str = r.get("human_label", "").strip()
            j_str = r.get("judge label", "").strip()
            if h_str != "":
                try:
                    h_val = int(float(h_str))
                    j_val = int(float(j_str))
                    if h_val in (0, 1, 2) and j_val in (0, 1, 2):
                        pairs.append((j_val, h_val))
                except ValueError:
                    pass
    return pairs, total


def main() -> None:
    blind_file = BLIND_PATH if BLIND_PATH.exists() else None
    key_file = KEY_PATH if KEY_PATH.exists() else None
    single_file = None

    if len(sys.argv) == 3:
        blind_file = Path(sys.argv[1])
        key_file = Path(sys.argv[2])
    elif len(sys.argv) == 2:
        single_file = Path(sys.argv[1])

    pairs, total_rows = load_labeled_pairs(
        blind_path=blind_file,
        key_path=key_file,
        single_file_path=single_file,
    )

    if not pairs:
        print(
            "ERROR: 'human_label' column is empty. No human annotations are available "
            "to compute agreement metrics or Cohen's kappa.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 65)
    print("  CareerPilot: Judge vs. Human Agreement Evaluation")
    print("=" * 65)
    if blind_file and key_file:
        print(f"  Blind file     : {blind_file.name}")
        print(f"  Key file       : {key_file.name}")
    else:
        print(f"  Data file      : {single_file or LEGACY_SPOT_CHECK_PATH}")
    print(f"  Total items    : {total_rows}")
    print(f"  Human labeled  : {len(pairs)} ({len(pairs)/total_rows*100.0:.1f}%)")
    print("-" * 65)

    judge_scores = [p[0] for p in pairs]
    human_scores = [p[1] for p in pairs]

    m = calculate_metrics(judge_scores, human_scores)

    print(f"  Exact Agreement           : {m['exact_agreement_pct']:.2f}%")
    print(f"  Off-by-One Agreement      : {m['off_by_one_pct']:.2f}%")
    print(f"  Cohen's Kappa (unweighted): {m['cohens_kappa']:.4f}")
    print(f"  Quadratic Weighted Kappa  : {m['quadratic_weighted_kappa']:.4f}")
    print(f"  Pearson Correlation (r)   : {m['pearson_r']:.4f}")
    print("-" * 65)
    print("  Per-Class Agreement (Judge Recall):")
    pca = m["per_class_agreement"]
    for c in [0, 1, 2]:
        print(f"    Class {c} ({'Not Relevant' if c == 0 else 'Partially Relevant' if c == 1 else 'Highly Relevant'}): {pca.get(c, 0.0):.2f}%")
    print("-" * 65)
    print("  Confusion Matrix (Rows: Judge Label, Columns: Human Label):")
    print("               Human: 0    Human: 1    Human: 2")
    mat = m["confusion_matrix"]
    for j in [0, 1, 2]:
        print(f"    Judge: {j}      {mat[j][0]:8d}    {mat[j][1]:8d}    {mat[j][2]:8d}")
    print("=" * 65)


if __name__ == "__main__":
    main()
