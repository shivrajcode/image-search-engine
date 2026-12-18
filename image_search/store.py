"""SQLite metadata store.

The database is the source of truth: it holds every image's metadata *and* its embedding,
so the in-memory vector index can always be rebuilt from it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256        TEXT    NOT NULL UNIQUE,
    filename      TEXT    NOT NULL,
    original_name TEXT,
    title         TEXT,
    source_url    TEXT,
    tags          TEXT    NOT NULL DEFAULT '[]',
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    embedding     BLOB    NOT NULL,
    created_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_RECORD_COLUMNS = (
    "id, sha256, filename, original_name, title, source_url, tags, width, height, created_at"
)


@dataclass(frozen=True)
class ImageRecord:
    id: int
    sha256: str
    filename: str
    original_name: str | None
    title: str | None
    source_url: str | None
    tags: list[str]
    width: int
    height: int
    created_at: str


@dataclass(frozen=True)
class NewImageRecord:
    sha256: str
    filename: str
    original_name: str | None
    title: str | None
    source_url: str | None
    tags: list[str]
    width: int
    height: int


class DuplicateImageError(Exception):
    """An image with the same content hash is already stored."""


class MetadataStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- meta -------------------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # -- images -----------------------------------------------------------------------------

    def insert(self, record: NewImageRecord, embedding: np.ndarray) -> ImageRecord:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            try:
                cursor = self._conn.execute(
                    "INSERT INTO images (sha256, filename, original_name, title, source_url, "
                    "tags, width, height, embedding, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.sha256,
                        record.filename,
                        record.original_name,
                        record.title,
                        record.source_url,
                        json.dumps(record.tags),
                        record.width,
                        record.height,
                        _to_blob(embedding),
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateImageError(record.sha256) from exc
            new_id = cursor.lastrowid
        assert new_id is not None
        return ImageRecord(
            id=new_id,
            sha256=record.sha256,
            filename=record.filename,
            original_name=record.original_name,
            title=record.title,
            source_url=record.source_url,
            tags=list(record.tags),
            width=record.width,
            height=record.height,
            created_at=created_at,
        )

    def get(self, image_id: int) -> ImageRecord | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM images WHERE id = ?", (image_id,)
            ).fetchone()
        return None if row is None else _row_to_record(row)

    def get_by_sha256(self, sha256: str) -> ImageRecord | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM images WHERE sha256 = ?", (sha256,)
            ).fetchone()
        return None if row is None else _row_to_record(row)

    def get_many(self, ids: Sequence[int]) -> dict[int, ImageRecord]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM images WHERE id IN ({placeholders})",
                tuple(int(i) for i in ids),
            ).fetchall()
        return {int(row["id"]): _row_to_record(row) for row in rows}

    def get_embedding(self, image_id: int) -> np.ndarray | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT embedding FROM images WHERE id = ?", (image_id,)
            ).fetchone()
        return None if row is None else _from_blob(row["embedding"])

    def list(self, offset: int, limit: int) -> list[ImageRecord]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_RECORD_COLUMNS} FROM images ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM images").fetchone()
        return int(row["n"])

    def delete(self, image_id: int) -> ImageRecord | None:
        with self._lock:
            row = self._conn.execute(
                f"DELETE FROM images WHERE id = ? RETURNING {_RECORD_COLUMNS}", (image_id,)
            ).fetchone()
        return None if row is None else _row_to_record(row)

    def update_embedding(self, image_id: int, embedding: np.ndarray) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE images SET embedding = ? WHERE id = ?", (_to_blob(embedding), image_id)
            )

    def iter_records(self, batch_size: int = 256) -> Iterator[list[ImageRecord]]:
        """Yield all records in id order, in batches."""
        last_id = 0
        while True:
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM images WHERE id > ? ORDER BY id LIMIT ?",
                    (last_id, batch_size),
                ).fetchall()
            if not rows:
                return
            yield [_row_to_record(row) for row in rows]
            last_id = int(rows[-1]["id"])

    def iter_embeddings(self, batch_size: int = 4096) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(ids, vectors)`` for all stored images, in batches."""
        last_id = 0
        while True:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id, embedding FROM images WHERE id > ? ORDER BY id LIMIT ?",
                    (last_id, batch_size),
                ).fetchall()
            if not rows:
                return
            ids = np.fromiter((int(row["id"]) for row in rows), dtype=np.int64, count=len(rows))
            vectors = np.stack([_from_blob(row["embedding"]) for row in rows])
            yield ids, vectors
            last_id = int(ids[-1])


def _to_blob(embedding: np.ndarray) -> bytes:
    return np.ascontiguousarray(embedding, dtype="<f4").tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32)


def _row_to_record(row: sqlite3.Row) -> ImageRecord:
    return ImageRecord(
        id=int(row["id"]),
        sha256=row["sha256"],
        filename=row["filename"],
        original_name=row["original_name"],
        title=row["title"],
        source_url=row["source_url"],
        tags=list(json.loads(row["tags"])),
        width=int(row["width"]),
        height=int(row["height"]),
        created_at=row["created_at"],
    )
