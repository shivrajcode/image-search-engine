"""In-memory nearest-neighbour index over L2-normalized embeddings (cosine similarity)."""

from __future__ import annotations

import threading

import numpy as np

_INITIAL_CAPACITY = 1024


class VectorIndex:
    """Exact inner-product search keyed by image id.

    Vectors must be L2-normalized, so the inner product equals cosine similarity. Search is one
    BLAS matrix-vector product over a contiguous matrix: about 2 GB of RAM and tens of
    milliseconds per query for a million 512-dimensional vectors on one CPU.
    """

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._vectors = np.zeros((_INITIAL_CAPACITY, dim), dtype=np.float32)
        self._ids = np.zeros(_INITIAL_CAPACITY, dtype=np.int64)
        self._rows: dict[int, int] = {}  # image id -> row in _vectors
        self._size = 0
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return self._size

    def add(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        vectors = self._as_matrix(vectors)
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("ids must be unique")
        with self._lock:
            if any(int(i) in self._rows for i in ids):
                raise ValueError("an id is already in the index")
            self._reserve(self._size + len(ids))
            end = self._size + len(ids)
            self._vectors[self._size : end] = vectors
            self._ids[self._size : end] = ids
            for offset, image_id in enumerate(ids.tolist()):
                self._rows[image_id] = self._size + offset
            self._size = end

    def remove(self, ids: np.ndarray) -> int:
        """Remove ids from the index; returns how many were present."""
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        with self._lock:
            removed = 0
            for image_id in ids.tolist():
                row = self._rows.pop(image_id, None)
                if row is None:
                    continue
                # Move the last row into the hole to keep storage contiguous.
                last = self._size - 1
                if row != last:
                    moved_id = int(self._ids[last])
                    self._vectors[row] = self._vectors[last]
                    self._ids[row] = moved_id
                    self._rows[moved_id] = row
                self._size = last
                removed += 1
            return removed

    def search(
        self, query: np.ndarray, k: int, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return up to ``k`` ``(id, similarity)`` pairs, best first."""
        if k <= 0:
            return []
        query = self._as_matrix(query)
        if len(query) != 1:
            raise ValueError("search takes exactly one query vector")
        exclude = exclude or set()
        with self._lock:
            if self._size == 0:
                return []
            scores = self._vectors[: self._size] @ query[0]
            ids = self._ids[: self._size].copy()

        fetch = min(k + len(exclude), len(scores))
        if fetch < len(scores):
            top = np.argpartition(-scores, fetch - 1)[:fetch]
        else:
            top = np.arange(len(scores))
        top = top[np.argsort(-scores[top], kind="stable")]
        hits = [(int(ids[row]), float(scores[row])) for row in top if int(ids[row]) not in exclude]
        return hits[:k]

    def _reserve(self, capacity: int) -> None:
        if capacity <= len(self._ids):
            return
        new_capacity = max(capacity, 2 * len(self._ids))
        vectors = np.zeros((new_capacity, self.dim), dtype=np.float32)
        vectors[: self._size] = self._vectors[: self._size]
        ids = np.zeros(new_capacity, dtype=np.int64)
        ids[: self._size] = self._ids[: self._size]
        self._vectors, self._ids = vectors, ids

    def _as_matrix(self, vectors: np.ndarray) -> np.ndarray:
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dimension {self.dim}, got shape {matrix.shape}")
        return matrix
