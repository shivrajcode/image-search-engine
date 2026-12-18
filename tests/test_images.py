import io

import pytest
from PIL import Image

from image_search.images import CropBox, InvalidImageError, crop, decode_image

from .conftest import make_image

MAX_PIXELS = 10_000_000


@pytest.mark.parametrize(
    ("fmt", "extension"), [("PNG", ".png"), ("JPEG", ".jpg"), ("WEBP", ".webp")]
)
def test_decodes_supported_formats(fmt, extension):
    decoded = decode_image(make_image("blue", size=(40, 30), fmt=fmt), MAX_PIXELS)
    assert decoded.extension == extension
    assert (decoded.width, decoded.height) == (40, 30)
    assert decoded.image.mode == "RGB"
    assert len(decoded.sha256) == 64


def test_identical_bytes_share_a_hash():
    data = make_image("red")
    assert decode_image(data, MAX_PIXELS).sha256 == decode_image(data, MAX_PIXELS).sha256
    assert (
        decode_image(data, MAX_PIXELS).sha256 != decode_image(make_image("blue"), MAX_PIXELS).sha256
    )


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_rejects_non_images(data):
    with pytest.raises(InvalidImageError):
        decode_image(data, MAX_PIXELS)


def test_rejects_unsupported_format():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="TIFF")
    with pytest.raises(InvalidImageError, match="unsupported format"):
        decode_image(buffer.getvalue(), MAX_PIXELS)


def test_rejects_too_many_pixels():
    with pytest.raises(InvalidImageError, match="limit"):
        decode_image(make_image(size=(100, 100)), max_pixels=9_999)


def test_transparency_is_flattened_onto_white():
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 0)).save(buffer, format="PNG")
    decoded = decode_image(buffer.getvalue(), MAX_PIXELS)
    assert decoded.image.getpixel((0, 0)) == (255, 255, 255)


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (40, 20), (0, 0, 255))
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90° clockwise on display
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    decoded = decode_image(buffer.getvalue(), MAX_PIXELS)
    assert (decoded.width, decoded.height) == (20, 40)


def test_crop_uses_normalized_coordinates():
    image = Image.new("RGB", (200, 100))
    region = crop(image, CropBox(0.25, 0.5, 0.5, 0.5))
    assert region.size == (100, 50)


def test_tiny_crop_is_at_least_one_pixel():
    image = Image.new("RGB", (10, 10))
    assert crop(image, CropBox(0.99, 0.99, 0.0001, 0.0001)).size == (1, 1)


@pytest.mark.parametrize(
    "box",
    [
        (-0.1, 0, 0.5, 0.5),
        (0, 1.0, 0.5, 0.5),
        (0, 0, 0, 0.5),
        (0.6, 0, 0.5, 0.5),
        (0, 0.6, 0.5, 0.5),
        (float("nan"), 0, 0.5, 0.5),
    ],
)
def test_invalid_crop_boxes_are_rejected(box):
    with pytest.raises(InvalidImageError):
        CropBox(*box)
