"""Generate Stratified Blind Spot Check and Ground Truth Key for Relevance Judge.

Creates:
- eval/spot_check_blind.csv: shuffled 120 items (40 per judge score: 0, 1, 2)
  Columns: id, query, chunk text, human_label (empty for blinded annotation)
- eval/spot_check_key.csv: matching ground truth key
  Columns: id, query_id, chunk_id, judge label, reason
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = ROOT_DIR / "eval" / "labels.jsonl"
BLIND_PATH = ROOT_DIR / "eval" / "spot_check_blind.csv"
KEY_PATH = ROOT_DIR / "eval" / "spot_check_key.csv"


def generate_blind_spot_check(
    labels_path: Path = LABELS_PATH,
    blind_path: Path = BLIND_PATH,
    key_path: Path = KEY_PATH,
    samples_per_class: int = 40,
    seed: int = 42,
) -> None:
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    # Group labels by score
    by_score: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    record = json.loads(line)
                    score = int(record.get("score", 0))
                    if score in by_score:
                        by_score[score].append(record)
                except Exception:
                    pass

    rng = random.Random(seed)
    selected_items: list[dict[str, Any]] = []

    for s in [0, 1, 2]:
        pool = by_score[s]
        if len(pool) < samples_per_class:
            raise ValueError(f"Insufficient samples for score {s}: found {len(pool)}, need {samples_per_class}")
        sampled = rng.sample(pool, samples_per_class)
        selected_items.extend(sampled)

    # Shuffle the combined 120 items
    rng.shuffle(selected_items)

    # Assign IDs
    blind_rows: list[list[str]] = []
    key_rows: list[list[str]] = []

    for idx, item in enumerate(selected_items, start=1):
        item_id = f"item_{idx:03d}"
        query = str(item.get("query", "")).strip()
        content = " ".join(str(item.get("content", "")).split())
        query_id = str(item.get("query_id", "")).strip()
        chunk_id = str(item.get("chunk_id", "")).strip()
        judge_label = str(item.get("score", 0))
        reason = str(item.get("reason", "")).strip()

        # Blind CSV: id, query, chunk text, human_label
        blind_rows.append([item_id, query, content, ""])

        # Key CSV: id, query_id, chunk_id, judge label, reason
        key_rows.append([item_id, query_id, chunk_id, judge_label, reason])

    # Write blind CSV
    with blind_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "chunk text", "human_label"])
        writer.writerows(blind_rows)

    # Write key CSV
    with key_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query_id", "chunk_id", "judge label", "reason"])
        writer.writerows(key_rows)

    print(f"Successfully generated {len(selected_items)} spot-check items (stratified {samples_per_class} per class).")
    print(f"Blind CSV: {blind_path}")
    print(f"Key CSV:   {key_path}")


if __name__ == "__main__":
    generate_blind_spot_check()
