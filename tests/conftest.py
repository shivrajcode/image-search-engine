from __future__ import annotations

import hashlib
import io
from collections.abc import Iterator, Sequence

import numpy as np
import pytest
from PIL import Image

from image_search.config import Settings
from image_search.engine import SearchEngine

COLORS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
}
LABELS = ["red", "green", "blue"]
_GRID = 8


class FakeEmbedder:
    """Deterministic stand-in for CLIP.

    An image maps to its downsampled pixels; a text naming a color maps to the vector of a
    solid image of that color, so text and image queries meet in the same space.
    """

    def __init__(self, model_id: str = "fake/1") -> None:
        self.model_id = model_id
        self.dim = _GRID * _GRID * 3
        self.image_calls = 0

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        self.image_calls += len(images)
        return np.stack([self._pixels(img) for img in images]) if images else self._empty()

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._text(t) for t in texts]) if texts else self._empty()

    def _pixels(self, image: Image.Image) -> np.ndarray:
        small = image.convert("RGB").resize((_GRID, _GRID), Image.Resampling.BILINEAR)
        vector = np.asarray(small, dtype=np.float32).reshape(-1) + 1.0
        return vector / np.linalg.norm(vector)

    def _text(self, text: str) -> np.ndarray:
        for name, rgb in COLORS.items():
            if name in text.lower():
                return self._pixels(Image.new("RGB", (_GRID, _GRID), rgb))
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        vector = np.random.default_rng(seed).random(self.dim, dtype=np.float32)
        return vector / np.linalg.norm(vector)

    def _empty(self) -> np.ndarray:
        return np.zeros((0, self.dim), dtype=np.float32)


def make_image(
    color: str | tuple[int, int, int] = "red",
    size: tuple[int, int] = (64, 48),
    fmt: str = "PNG",
    mode: str = "RGB",
) -> bytes:
    rgb = COLORS[color] if isinstance(color, str) else color
    fill = (*rgb, 255) if mode == "RGBA" else rgb
    buffer = io.BytesIO()
    Image.new(mode, size, fill).save(buffer, format=fmt)
    return buffer.getvalue()


def make_split_image(left: str, right: str, size: tuple[int, int] = (64, 32)) -> bytes:
    """An image whose left half is one color and right half another."""
    width, height = size
    image = Image.new("RGB", size, COLORS[left])
    image.paste(Image.new("RGB", (width // 2, height), COLORS[right]), (width // 2, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", default_top_k=10, recognition_top_k=3)


@pytest.fixture
def engine(settings) -> Iterator[SearchEngine]:
    instance = SearchEngine(settings, FakeEmbedder(), LABELS)
    yield instance
    instance.close()
