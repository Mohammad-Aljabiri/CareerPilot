"""CLI runner to convert jobs_clean.jsonl into section-based job_chunks.jsonl."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to path for imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from careerpilot.chunker import process_jobs_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk cleaned job postings into section-based chunks with metadata.")
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "data" / "jobs_clean.jsonl",
        help="Path to input cleaned jobs JSONL file (default: data/jobs_clean.jsonl)",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "data" / "job_chunks.jsonl",
        help="Path to output job chunks JSONL file (default: data/job_chunks.jsonl)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1600,
        help="Maximum characters per chunk content (default: 1600)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=150,
        help="Character overlap between split sub-chunks (default: 150)",
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file {args.input} does not exist.", file=sys.stderr)
        sys.exit(1)

    print(f"==> CareerPilot Section Chunker")
    print(f"  Input : {args.input}")
    print(f"  Output: {args.output}")
    print(f"  Max characters per chunk: {args.max_chars}")
    print(f"  Overlap: {args.overlap}")
    print("-" * 50)

    start_time = time.time()
    summary = process_jobs_file(
        input_path=args.input,
        output_path=args.output,
        max_chars=args.max_chars,
        overlap=args.overlap,
    )
    elapsed = time.time() - start_time

    print(f"Successfully processed {summary['total_jobs']:,} jobs into {summary['total_chunks']:,} chunks in {elapsed:.2f}s")
    print(f"Average chunks per job: {summary['avg_chunks_per_job']}")
    print(f"Content Length Stats (chars): {summary['content_length_stats']}")
    print("\nSection breakdown:")
    for sec, count in sorted(summary["section_counts"].items(), key=lambda x: -x[1]):
        pct = (count / summary["total_chunks"]) * 100
        print(f"  - {sec:18s}: {count:6d} ({pct:5.1f}%)")
    print(f"\nSaved chunks to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
