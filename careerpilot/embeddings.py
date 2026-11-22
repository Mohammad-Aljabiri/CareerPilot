"""Embedding service for CareerPilot using BAAI/bge-m3 dense and sparse representations."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class BGEM3Embedder:
    """Wrapper around FlagEmbedding's BGEM3FlagModel to compute dense and sparse vectors."""

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-m3",
        use_fp16: bool | None = None,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        import torch
        from FlagEmbedding import BGEM3FlagModel

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if use_fp16 is None:
            self.use_fp16 = self.device == "cuda"
        else:
            self.use_fp16 = use_fp16

        self.max_length = max_length
        self.model_name = model_name_or_path

        logger.info(
            "Initializing BGEM3FlagModel ('%s') on device='%s', use_fp16=%s, max_length=%d",
            self.model_name,
            self.device,
            self.use_fp16,
            self.max_length,
        )
        self.model = BGEM3FlagModel(
            model_name_or_path=self.model_name,
            use_fp16=self.use_fp16,
            device=self.device,
        )

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_length: int | None = None,
    ) -> tuple[np.ndarray, list[dict[int, float]]]:
        """Encode a batch of texts into dense vectors and sparse lexical weights.

        Returns:
            dense_vectors: np.ndarray of shape (N, 1024)
            sparse_vectors: list of dicts mapping integer token ID -> float weight
        """
        if not texts:
            return np.empty((0, 1024), dtype=np.float32), []

        effective_max_length = max_length or self.max_length

        encoded = self.model.encode(
            texts,
            batch_size=batch_size,
            max_length=effective_max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        dense_vecs = encoded["dense_vecs"]
        if not isinstance(dense_vecs, np.ndarray):
            dense_vecs = np.array(dense_vecs, dtype=np.float32)
        else:
            dense_vecs = dense_vecs.astype(np.float32)

        raw_sparse = encoded["lexical_weights"]
        sparse_list: list[dict[int, float]] = []

        for item in raw_sparse:
            # Map string token ID keys to integer keys for Qdrant SparseVector format
            converted: dict[int, float] = {}
            if isinstance(item, dict):
                for k, v in item.items():
                    try:
                        token_id = int(k)
                        converted[token_id] = float(v)
                    except (ValueError, TypeError):
                        continue
            sparse_list.append(converted)

        return dense_vecs, sparse_list

    def embed_query(
        self,
        query: str,
        max_length: int | None = None,
    ) -> tuple[list[float], dict[int, float]]:
        """Encode a single search query into dense and sparse representations.

        Returns:
            dense: list of 1024 floats
            sparse: dict mapping integer token ID -> float weight
        """
        dense_batch, sparse_batch = self.embed_texts([query], batch_size=1, max_length=max_length)
        dense_list = dense_batch[0].tolist()
        sparse_dict = sparse_batch[0] if sparse_batch else {}
        return dense_list, sparse_dict
