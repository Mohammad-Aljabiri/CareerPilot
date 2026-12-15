"""CLI ingestion pipeline to index the full job corpus into Qdrant using BGE-M3 dense + sparse on CUDA FP16.

Features:
- Configurable Qdrant target via --qdrant-url or QDRANT_URL environment variable.
- Resumable ingestion: skips already-indexed point IDs using deterministic UUIDv5 generation.
- Fast migration from existing local storage.sqlite if available.
- Batch upserts with tqdm progress bar.
- BGE-M3 dense + sparse embeddings with CUDA FP16 acceleration.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException
from tqdm import tqdm

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from careerpilot.chunker import chunk_job
from careerpilot.config import DEFAULT_DATA_DIR, get_settings
from careerpilot.embeddings import BGEM3Embedder
from careerpilot.vector_store import CareerPilotVectorStore, generate_point_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("careerpilot.ingest")


def stream_all_chunks(input_path: Path) -> Iterator[dict[str, Any]]:
    """Stream chunks from chunk file or chunk raw jobs on the fly."""
    chunks_file = input_path.parent / "job_chunks.jsonl"

    # If input is jobs_clean.jsonl and job_chunks.jsonl already exists, prefer job_chunks.jsonl
    if input_path.name == "jobs_clean.jsonl" and chunks_file.exists():
        logger.info("Streaming pre-chunked corpus from '%s'...", chunks_file)
        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    # Otherwise stream directly from input file
    logger.info("Reading input from '%s'...", input_path)
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            # If line is already a chunk
            if "chunk_id" in record:
                yield record
            else:
                # If line is a raw job posting from jobs_clean.jsonl, chunk it on the fly
                chunks = chunk_job(record)
                yield from chunks


def count_total_chunks(input_path: Path) -> int:
    """Fast line count of the chunk dataset."""
    chunks_file = input_path.parent / "job_chunks.jsonl"
    target = chunks_file if (input_path.name == "jobs_clean.jsonl" and chunks_file.exists()) else input_path
    count = 0
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def migrate_local_sqlite_if_empty(
    vector_store: CareerPilotVectorStore,
    collection_name: str,
    existing_ids: set[str],
) -> int:
    """Migrate precomputed points from local sqlite storage if collection is empty."""
    if existing_ids:
        return 0

    sqlite_path = (
        ROOT_DIR
        / "knowledge-base"
        / "qdrant_db"
        / "collection"
        / collection_name
        / "storage.sqlite"
    )
    if not sqlite_path.exists():
        return 0

    logger.info(
        "Found existing local SQLite storage at '%s'. Migrating pre-embedded points to server...",
        sqlite_path,
    )
    migrated = 0
    batch: list[Any] = []
    batch_size = 256

    try:
        conn = sqlite3.connect(str(sqlite_path))
        cursor = conn.cursor()
        cursor.execute("SELECT point FROM points")
        rows = cursor.fetchall()

        pbar = tqdm(total=len(rows), desc="Migrating precomputed points", unit="point")
        for row in rows:
            point_obj = pickle.loads(row[0])
            batch.append(point_obj)
            existing_ids.add(str(point_obj.id))

            if len(batch) >= batch_size:
                vector_store.client.upsert(
                    collection_name=collection_name,
                    points=batch,
                    wait=True,
                )
                migrated += len(batch)
                pbar.update(len(batch))
                batch = []

        if batch:
            vector_store.client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
            migrated += len(batch)
            pbar.update(len(batch))

        pbar.close()
        conn.close()
        logger.info("Successfully migrated %d precomputed points into Qdrant server!", migrated)
    except (
        sqlite3.Error,
        pickle.PickleError,
        ApiException,
        ResponseHandlingException,
        OSError,
        RuntimeError,
        ValueError,
    ) as e:
        logger.warning("Could not migrate from local sqlite: %s", e)

    return migrated


def main() -> None:
    settings = get_settings()

    parser = argparse.ArgumentParser(
        description="Ingest full job corpus into Qdrant using BGE-M3 dense and sparse embeddings."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_DIR / "jobs_clean.jsonl",
        help="Path to input jobs_clean.jsonl or job_chunks.jsonl file",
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
        help=f"Path to local Qdrant storage directory (default: {settings.qdrant_path})",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=settings.collection_name,
        help=f"Qdrant collection name (default: {settings.collection_name})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for upserting into Qdrant (default: 64)",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=32,
        help="Sub-batch size for BGE-M3 model forward passes (default: 32)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate Qdrant collection from scratch",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for embeddings ('cuda' or 'cpu', default: auto-detected)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Use FP16 precision on CUDA (default: True)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum token length for embeddings (default: 512)",
    )

    args = parser.parse_args()

    if not args.input.exists():
        logger.error("Input file '%s' does not exist.", args.input)
        sys.exit(1)

    print("=" * 65)
    print("  CareerPilot: Full Corpus Vector Ingestion Pipeline")
    print("=" * 65)
    print(f"  Input File    : {args.input}")
    print(f"  Qdrant URL    : {args.qdrant_url or 'Unset (local path fallback)'}")
    print(f"  Qdrant Path   : {args.qdrant_path}")
    print(f"  Collection    : {args.collection}")
    print(f"  Batch Size    : {args.batch_size}")
    print(f"  Device        : {args.device} (CUDA available: {torch.cuda.is_available()})")
    print(f"  FP16 Enabled  : {args.fp16}")
    print(f"  Max Length    : {args.max_length}")
    print(f"  Recreate Index: {args.recreate}")
    print("-" * 65)

    # 1. Initialize Vector Store
    logger.info("Initializing Vector Store client...")
    vector_store = CareerPilotVectorStore(
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
    )
    vector_store.init_collection(recreate=args.recreate, dense_dim=settings.dense_vector_dim)

    # 2. Resumable Check: Query existing indexed point IDs
    logger.info("Checking for existing indexed point IDs...")
    existing_ids = vector_store.get_existing_point_ids(args.collection)
    logger.info("Found %d points already indexed in collection '%s'.", len(existing_ids), args.collection)

    # If collection is empty and running against server, attempt fast seed from local storage if available
    if not args.recreate and len(existing_ids) == 0 and args.qdrant_url:
        migrate_local_sqlite_if_empty(vector_store, args.collection, existing_ids)

    # 3. Stream chunks and filter already-indexed points
    total_corpus_chunks = count_total_chunks(args.input)
    logger.info("Total chunks in corpus: %d | Already indexed: %d", total_corpus_chunks, len(existing_ids))

    if len(existing_ids) >= total_corpus_chunks:
        logger.info("All %d chunks are already indexed! No new embeddings needed.", total_corpus_chunks)
        final_count = vector_store.count()
        print("-" * 65)
        print(f"Collection '{args.collection}' Final Point Count: {final_count:,}")
        print("=" * 65)
        return

    # 4. Initialize Embedder on CUDA FP16
    use_fp16 = args.fp16 and (args.device == "cuda" or (args.device is None and torch.cuda.is_available()))
    logger.info("Loading BGE-M3 Embedder model (device=%s, fp16=%s)...", args.device, use_fp16)
    embedder = BGEM3Embedder(
        model_name_or_path=settings.embedding_model_name,
        device=args.device,
        use_fp16=use_fp16,
        max_length=args.max_length,
    )

    # 5. Ingestion Loop with tqdm Progress Bar
    start_time = time.time()
    newly_indexed = 0
    batch_buffer: list[dict[str, Any]] = []

    pbar = tqdm(
        total=total_corpus_chunks,
        initial=len(existing_ids),
        desc="Indexing Corpus",
        unit="chunk",
        dynamic_ncols=True,
    )

    chunks_stream = stream_all_chunks(args.input)

    for chunk in chunks_stream:
        chunk_id = str(chunk.get("chunk_id", ""))
        point_id = generate_point_id(chunk_id)

        # Resumable skip: check deterministic point ID
        if point_id in existing_ids:
            continue

        batch_buffer.append(chunk)

        if len(batch_buffer) >= args.batch_size:
            texts = [c.get("text") or c.get("content", "") for c in batch_buffer]

            # Generate dense and sparse embeddings with BGE-M3 on CUDA FP16
            dense_vecs, sparse_list = embedder.embed_texts(
                texts=texts,
                batch_size=min(args.encode_batch_size, len(texts)),
                max_length=args.max_length,
            )

            # Upsert batch into Qdrant
            upserted = vector_store.upsert_chunks(
                chunks=batch_buffer,
                dense_vectors=dense_vecs,
                sparse_vectors=sparse_list,
                batch_size=args.batch_size,
            )

            for c in batch_buffer:
                existing_ids.add(generate_point_id(str(c.get("chunk_id", ""))))

            newly_indexed += upserted
            pbar.update(len(batch_buffer))

            elapsed = time.time() - start_time
            rate = newly_indexed / elapsed if elapsed > 0 else 0
            pbar.set_postfix({"new": newly_indexed, "rate": f"{rate:.1f} c/s"})

            batch_buffer = []

    # Final remaining batch
    if batch_buffer:
        texts = [c.get("text") or c.get("content", "") for c in batch_buffer]
        dense_vecs, sparse_list = embedder.embed_texts(
            texts=texts,
            batch_size=min(args.encode_batch_size, len(texts)),
            max_length=args.max_length,
        )
        upserted = vector_store.upsert_chunks(
            chunks=batch_buffer,
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_list,
            batch_size=args.batch_size,
        )
        for c in batch_buffer:
            existing_ids.add(generate_point_id(str(c.get("chunk_id", ""))))
        newly_indexed += upserted
        pbar.update(len(batch_buffer))

    pbar.close()

    total_time = time.time() - start_time
    logger.info(
        "Ingestion completed! Newly indexed: %d chunks in %.2fs (%.1f chunks/s)",
        newly_indexed,
        total_time,
        newly_indexed / total_time if total_time > 0 else 0,
    )

    # 6. Verify Collection Count
    collection_count = vector_store.count()
    print("-" * 65)
    print(f"Collection '{args.collection}' Final Point Count: {collection_count:,}")
    print("=" * 65)


if __name__ == "__main__":
    main()
