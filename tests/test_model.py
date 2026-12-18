"""End-to-end check against the real CLIP model (downloads ~600 MB of weights on first run).

Run with ``IMAGE_SEARCH_RUN_MODEL_TESTS=1 pytest -m model``.
"""

import io
import os

import pytest
from PIL import Image, ImageDraw

from image_search.config import Settings
from image_search.engine import NewImage, build_engine

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        os.environ.get("IMAGE_SEARCH_RUN_MODEL_TESTS") != "1",
        reason="set IMAGE_SEARCH_RUN_MODEL_TESTS=1 to run real-model tests",
    ),
]


def drawing(shape: str, color: str) -> bytes:
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    if shape == "circle":
        draw.ellipse((40, 40, 184, 184), fill=color)
    else:
        draw.rectangle((40, 40, 184, 184), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_clip_engine_end_to_end(tmp_path):
    engine = build_engine(Settings(data_dir=tmp_path, device="cpu"))
    try:
        results = engine.add_images(
            [
                NewImage(data=drawing("circle", "red"), title="red circle"),
                NewImage(data=drawing("square", "blue"), title="blue square"),
            ]
        )
        red_circle, blue_square = (r.record for r in results)

        by_text = engine.search_by_text("a blue square", k=2)
        assert by_text[0].record.id == blue_square.id

        by_image = engine.search_by_image(drawing("circle", "darkred"), k=2)
        assert by_image.hits[0].record.id == red_circle.id
        assert by_image.labels
    finally:
        engine.close()
