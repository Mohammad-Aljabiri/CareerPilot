"""Verification script for CareerPilot vector indexing.

Validates:
1. Total points indexed in Qdrant collection.
2. Unique job IDs indexed vs total jobs in Pandas DataFrame.
3. Fails (exit code 1) if unique job IDs differ from total jobs in DataFrame.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from careerpilot.config import DEFAULT_DATA_DIR, get_settings
from careerpilot.pandas_engine import PandasAnalyticsEngine
from careerpilot.vector_store import CareerPilotVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("careerpilot.verify")


def verify(
    collection_name: str | None = None,
    qdrant_url: str | None = None,
    qdrant_path: str | Path | None = None,
    jobs_file: str | Path | None = None,
) -> bool:
    settings = get_settings()
    collection = collection_name or settings.collection_name
    data_file = Path(jobs_file) if jobs_file else (DEFAULT_DATA_DIR / "jobs_clean.jsonl")

    # 1. Connect to Qdrant
    vector_store = CareerPilotVectorStore(
        collection_name=collection,
        qdrant_url=qdrant_url or settings.qdrant_url,
        qdrant_path=qdrant_path or settings.qdrant_path,
    )

    if not vector_store.collection_exists(collection):
        logger.error("Collection '%s' does not exist in Qdrant!", collection)
        return False

    total_points = vector_store.count()
    indexed_job_ids = vector_store.get_all_job_ids(collection)
    total_unique_indexed = len(indexed_job_ids)

    # 2. Load Pandas DataFrame
    pandas_engine = PandasAnalyticsEngine(data_path=data_file)
    df = pandas_engine.df
    total_df_jobs = len(df)
    df_job_ids = set(str(jid) for jid in df["job_id"].unique()) if not df.empty else set()

    missing_in_index = df_job_ids - indexed_job_ids
    extra_in_index = indexed_job_ids - df_job_ids

    # 3. Print verification summary
    print("\n" + "=" * 65)
    print("      CareerPilot Indexing Verification Report")
    print("=" * 65)
    mode_desc = f"Server ({qdrant_url or settings.qdrant_url})" if (qdrant_url or settings.qdrant_url) else "Embedded/Local"
    print(f"  Target Mode        : {mode_desc}")
    print(f"  Collection Name    : {collection}")
    print(f"  Total Chunks/Points: {total_points:,}")
    print(f"  Unique Jobs Indexed: {total_unique_indexed:,}")
    print(f"  Total Jobs in DF   : {total_df_jobs:,}")
    print(f"  Missing Job IDs    : {len(missing_in_index):,}")
    print(f"  Extra Job IDs      : {len(extra_in_index):,}")
    print("-" * 65)

    if missing_in_index:
        sample_missing = list(missing_in_index)[:5]
        print(f"  Sample Missing IDs : {sample_missing}")

    if total_unique_indexed == total_df_jobs and not missing_in_index:
        print("  STATUS: SUCCESS - All DataFrame job IDs match indexed points.")
        print("=" * 65 + "\n")
        return True
    else:
        print("  STATUS: FAILED - Unique job IDs indexed differ from DataFrame total jobs.")
        print("=" * 65 + "\n")
        return False


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser(
        description="Verify Qdrant vector store point count and unique job IDs against jobs_clean.jsonl."
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=settings.collection_name,
        help=f"Qdrant collection name (default: {settings.collection_name})",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=settings.qdrant_url,
        help=f"Qdrant server URL (e.g. http://localhost:6333, default: {settings.qdrant_url})",
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=Path(settings.qdrant_path),
        help=f"Path to local Qdrant directory (default: {settings.qdrant_path})",
    )
    parser.add_argument(
        "--jobs-file",
        type=Path,
        default=DEFAULT_DATA_DIR / "jobs_clean.jsonl",
        help="Path to jobs_clean.jsonl file",
    )

    args = parser.parse_args()

    success = verify(
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
        jobs_file=args.jobs_file,
    )

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
