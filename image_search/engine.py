"""The search engine: ingests images and answers image, region and text queries."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .config import Settings
from .embedder import Embedder
from .images import CropBox, DecodedImage, InvalidImageError, crop, decode_image
from .index import VectorIndex
from .store import DuplicateImageError, ImageRecord, MetadataStore, NewImageRecord

logger = logging.getLogger(__name__)

MAX_TITLE_LENGTH = 300
MAX_URL_LENGTH = 2048
MAX_TAGS = 32
MAX_TAG_LENGTH = 64
MAX_QUERY_LENGTH = 500
_MODEL_META_KEY = "model_id"
# CLIP's learned logit scale is ~100; it turns cosine similarities into sharp label probabilities.
_LABEL_LOGIT_SCALE = 100.0


class ModelMismatchError(RuntimeError):
    """The stored embeddings were produced by a different model than the configured one."""


class InvalidInputError(ValueError):
    """A caller-supplied value (title, URL, tag, query) failed validation."""


@dataclass(frozen=True)
class NewImage:
    data: bytes
    original_name: str | None = None
    title: str | None = None
    source_url: str | None = None
    tags: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class AddResult:
    record: ImageRecord | None
    created: bool
    error: str | None = None


@dataclass(frozen=True)
class SearchHit:
    record: ImageRecord
    score: float
    """Cosine similarity between the query and this image, in [-1, 1]."""


@dataclass(frozen=True)
class LabelScore:
    label: str
    score: float
    """Probability over the recognition vocabulary, in [0, 1]."""


@dataclass(frozen=True)
class ImageSearchResult:
    hits: list[SearchHit]
    labels: list[LabelScore]


def load_labels(path: Path | None = None) -> list[str]:
    """Read a label vocabulary: one label per line, ``#`` comments and blank lines ignored."""
    if path is None:
        text = resources.files("image_search").joinpath("labels.txt").read_text("utf-8")
    else:
        text = path.read_text("utf-8")
    labels: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        label = line.strip()
        if label and not label.startswith("#") and label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


class SearchEngine:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        labels: Sequence[str],
        *,
        allow_model_change: bool = False,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._write_lock = threading.Lock()
        settings.images_dir.mkdir(parents=True, exist_ok=True)
        self.store = MetadataStore(settings.db_path)
        try:
            self._stale = self._check_model(allow_model_change)
            self.index = VectorIndex(embedder.dim)
            if not self._stale:
                self._rebuild_index()
        except BaseException:
            self.store.close()
            raise

        self._labels = list(labels)
        self._label_vectors = (
            embedder.embed_texts([f"a photo of a {label}." for label in self._labels])
            if self._labels
            else np.zeros((0, embedder.dim), dtype=np.float32)
        )
        logger.info(
            "engine ready: model=%s images=%d labels=%d",
            embedder.model_id,
            len(self.index),
            len(self._labels),
        )

    @property
    def model_id(self) -> str:
        return self._embedder.model_id

    def close(self) -> None:
        self.store.close()

    # -- ingestion --------------------------------------------------------------------------

    def add_images(self, items: Sequence[NewImage]) -> list[AddResult]:
        """Index a batch of images. Duplicates (same bytes) return the existing record."""
        self._ensure_ready()
        results: list[AddResult | None] = [None] * len(items)
        pending: list[tuple[int, DecodedImage, NewImageRecord]] = []
        first_position_of: dict[str, int] = {}
        duplicate_of: dict[int, int] = {}

        for position, item in enumerate(items):
            try:
                decoded = decode_image(item.data, self._settings.max_image_pixels)
                record = NewImageRecord(
                    sha256=decoded.sha256,
                    filename=f"{decoded.sha256}{decoded.extension}",
                    original_name=_clean_text(item.original_name, MAX_TITLE_LENGTH),
                    title=_clean_text(item.title, MAX_TITLE_LENGTH),
                    source_url=_clean_url(item.source_url),
                    tags=_clean_tags(item.tags),
                    width=decoded.width,
                    height=decoded.height,
                )
            except (InvalidImageError, InvalidInputError) as exc:
                results[position] = AddResult(record=None, created=False, error=str(exc))
                continue

            existing = self.store.get_by_sha256(decoded.sha256)
            if existing is not None:
                results[position] = AddResult(record=existing, created=False)
            elif decoded.sha256 in first_position_of:
                duplicate_of[position] = first_position_of[decoded.sha256]
            else:
                first_position_of[decoded.sha256] = position
                pending.append((position, decoded, record))

        if pending:
            vectors = self._embedder.embed_images([decoded.image for _, decoded, _ in pending])
            for (position, _decoded, record), vector in zip(pending, vectors, strict=True):
                self._write_file(record.filename, items[position].data)
                with self._write_lock:
                    try:
                        stored = self.store.insert(record, vector)
                    except DuplicateImageError:
                        # Another request stored the same image concurrently.
                        existing = self.store.get_by_sha256(record.sha256)
                        results[position] = AddResult(record=existing, created=False)
                        continue
                    self.index.add(np.array([stored.id]), vector)
                results[position] = AddResult(record=stored, created=True)

        # Repeats within the batch resolve to whatever their first copy became.
        for position, first in duplicate_of.items():
            first_result = results[first]
            assert first_result is not None
            results[position] = AddResult(record=first_result.record, created=False)

        assert all(result is not None for result in results)
        return [result for result in results if result is not None]

    def add_image(self, item: NewImage) -> AddResult:
        return self.add_images([item])[0]

    def delete(self, image_id: int) -> bool:
        self._ensure_ready()
        with self._write_lock:
            record = self.store.delete(image_id)
            if record is None:
                return False
            self.index.remove(np.array([image_id]))
        self.image_path(record).unlink(missing_ok=True)
        return True

    # -- queries ----------------------------------------------------------------------------

    def search_by_image(
        self, data: bytes, k: int, region: CropBox | None = None
    ) -> ImageSearchResult:
        """Find catalog images similar to ``data`` (or to ``region`` of it) and name its content."""
        self._ensure_ready()
        decoded = decode_image(data, self._settings.max_image_pixels)
        query_image = crop(decoded.image, region) if region is not None else decoded.image
        vector = self._embedder.embed_images([query_image])[0]
        return ImageSearchResult(
            hits=self._to_hits(self.index.search(vector, self._clamp_k(k))),
            labels=self._recognize(vector),
        )

    def search_by_text(self, query: str, k: int) -> list[SearchHit]:
        self._ensure_ready()
        text = " ".join(query.split())
        if not text:
            raise InvalidInputError("query is empty")
        if len(text) > MAX_QUERY_LENGTH:
            raise InvalidInputError(f"query is longer than {MAX_QUERY_LENGTH} characters")
        vector = self._embedder.embed_texts([text])[0]
        return self._to_hits(self.index.search(vector, self._clamp_k(k)))

    def similar_to(self, image_id: int, k: int) -> list[SearchHit] | None:
        """Images most similar to an already indexed image; ``None`` if it does not exist."""
        self._ensure_ready()
        vector = self.store.get_embedding(image_id)
        if vector is None:
            return None
        pairs = self.index.search(vector, self._clamp_k(k), exclude={image_id})
        return self._to_hits(pairs)

    def get(self, image_id: int) -> ImageRecord | None:
        return self.store.get(image_id)

    def list(self, offset: int, limit: int) -> list[ImageRecord]:
        return self.store.list(offset, limit)

    def count(self) -> int:
        return self.store.count()

    def image_path(self, record: ImageRecord) -> Path:
        return self._settings.images_dir / record.filename

    # -- maintenance ------------------------------------------------------------------------

    def reindex(self, progress: Callable[[int, int], None] | None = None) -> int:
        """Re-embed every stored image with the configured model and rebuild the index."""
        total = self.store.count()
        missing = [
            record.filename
            for batch in self.store.iter_records()
            for record in batch
            if not self.image_path(record).is_file()
        ]
        if missing:
            listed = ", ".join(missing[:5])
            raise RuntimeError(
                f"{len(missing)} indexed image file(s) are missing from "
                f"{self._settings.images_dir} (e.g. {listed}); restore them or delete those "
                "images before reindexing"
            )

        done = 0
        with self._write_lock:
            for batch in self.store.iter_records(batch_size=self._settings.embed_batch_size):
                images = [
                    decode_image(self.image_path(r).read_bytes(), self._settings.max_image_pixels)
                    for r in batch
                ]
                vectors = self._embedder.embed_images([d.image for d in images])
                for record, vector in zip(batch, vectors, strict=True):
                    self.store.update_embedding(record.id, vector)
                done += len(batch)
                if progress is not None:
                    progress(done, total)
            self.store.set_meta(_MODEL_META_KEY, self._embedder.model_id)
            self.index = VectorIndex(self._embedder.dim)
            self._rebuild_index()
            self._stale = False
        return done

    # -- internals --------------------------------------------------------------------------

    def _check_model(self, allow_model_change: bool) -> bool:
        """Return True if stored embeddings are stale (model changed and reindex allowed)."""
        stored = self.store.get_meta(_MODEL_META_KEY)
        if stored is None or (stored != self.model_id and self.store.count() == 0):
            self.store.set_meta(_MODEL_META_KEY, self.model_id)
            return False
        if stored == self.model_id:
            return False
        if allow_model_change:
            return True
        raise ModelMismatchError(
            f"the catalog was indexed with model {stored!r} but {self.model_id!r} is configured; "
            "run `image-search reindex` to re-embed the catalog with the new model"
        )

    def _rebuild_index(self) -> None:
        for ids, vectors in self.store.iter_embeddings():
            self.index.add(ids, vectors)

    def _ensure_ready(self) -> None:
        if self._stale:
            raise ModelMismatchError("the catalog must be reindexed before it can be used")

    def _clamp_k(self, k: int) -> int:
        return max(1, min(int(k), self._settings.max_top_k))

    def _to_hits(self, pairs: list[tuple[int, float]]) -> list[SearchHit]:
        records = self.store.get_many([image_id for image_id, _ in pairs])
        return [
            SearchHit(record=records[image_id], score=score)
            for image_id, score in pairs
            if image_id in records
        ]

    def _recognize(self, vector: np.ndarray) -> list[LabelScore]:
        if not self._labels:
            return []
        logits = _LABEL_LOGIT_SCALE * (self._label_vectors @ vector)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        top = np.argsort(-probs)[: self._settings.recognition_top_k]
        return [LabelScore(label=self._labels[i], score=float(probs[i])) for i in top]

    def _write_file(self, filename: str, data: bytes) -> None:
        target = self._settings.images_dir / filename
        if target.exists():
            return
        fd, tmp = tempfile.mkstemp(dir=self._settings.images_dir, prefix=".upload-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _clean_text(value: str | None, max_length: int) -> str | None:
    if value is None:
        return None
    text = " ".join(value.split())
    if not text:
        return None
    if len(text) > max_length:
        raise InvalidInputError(f"text is longer than {max_length} characters")
    return text


def _clean_url(value: str | None) -> str | None:
    url = (value or "").strip()
    if not url:
        return None
    if len(url) > MAX_URL_LENGTH:
        raise InvalidInputError(f"source URL is longer than {MAX_URL_LENGTH} characters")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise InvalidInputError("source URL must be an absolute http(s) URL")
    return url


def _clean_tags(tags: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    for tag in tags:
        text = " ".join(tag.split()).lower()
        if not text or text in cleaned:
            continue
        if len(text) > MAX_TAG_LENGTH:
            raise InvalidInputError(f"tag {text[:20]!r}... is longer than {MAX_TAG_LENGTH}")
        cleaned.append(text)
    if len(cleaned) > MAX_TAGS:
        raise InvalidInputError(f"at most {MAX_TAGS} tags are allowed")
    return cleaned


def build_engine(settings: Settings, *, allow_model_change: bool = False) -> SearchEngine:
    """Create the production engine backed by the configured CLIP model."""
    from .embedder import ClipEmbedder

    embedder = ClipEmbedder(
        settings.clip_model,
        settings.clip_pretrained,
        device=settings.device,
        batch_size=settings.embed_batch_size,
    )
    logger.info("loaded %s on %s (dim=%d)", embedder.model_id, embedder.device, embedder.dim)
    return SearchEngine(
        settings,
        embedder,
        load_labels(settings.labels_file),
        allow_model_change=allow_model_change,
    )
