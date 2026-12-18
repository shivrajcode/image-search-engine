"""Decoding, validation and cropping of untrusted image uploads."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

# Pillow format name -> file extension used when the original bytes are stored.
SUPPORTED_FORMATS: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
}


class InvalidImageError(ValueError):
    """The bytes are not an image this engine accepts."""


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    """RGB pixels, EXIF orientation applied, transparency flattened onto white."""
    sha256: str
    extension: str
    width: int
    height: int


@dataclass(frozen=True)
class CropBox:
    """A region of an image in normalized coordinates (fractions of width/height, 0..1)."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(v != v for v in values):  # NaN
            raise InvalidImageError("crop values must be numbers")
        if not (0.0 <= self.x < 1.0 and 0.0 <= self.y < 1.0):
            raise InvalidImageError("crop origin must lie inside the image")
        if self.width <= 0.0 or self.height <= 0.0:
            raise InvalidImageError("crop width and height must be positive")
        tolerance = 1e-6
        if self.x + self.width > 1.0 + tolerance or self.y + self.height > 1.0 + tolerance:
            raise InvalidImageError("crop region extends past the image")


def decode_image(data: bytes, max_pixels: int) -> DecodedImage:
    """Validate ``data`` and decode it to RGB. Raises :class:`InvalidImageError`."""
    if not data:
        raise InvalidImageError("empty file")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format
            width, height = probe.size
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("file is not a readable image") from exc

    if image_format not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise InvalidImageError(f"unsupported format {image_format}; use one of {supported}")
    if width * height > max_pixels:
        raise InvalidImageError(f"image has {width * height} pixels; the limit is {max_pixels}")

    try:
        # verify() leaves the file unusable, so decode from a fresh handle.
        with Image.open(io.BytesIO(data)) as raw:
            oriented = ImageOps.exif_transpose(raw)
            rgb = _to_rgb(oriented)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("file is not a readable image") from exc

    return DecodedImage(
        image=rgb,
        sha256=hashlib.sha256(data).hexdigest(),
        extension=SUPPORTED_FORMATS[image_format],
        width=rgb.width,
        height=rgb.height,
    )


def crop(image: Image.Image, box: CropBox) -> Image.Image:
    """Cut ``box`` out of ``image``; the result is always at least 1x1 pixel."""
    left = min(round(box.x * image.width), image.width - 1)
    top = min(round(box.y * image.height), image.height - 1)
    right = max(left + 1, min(round((box.x + box.width) * image.width), image.width))
    bottom = max(top + 1, min(round((box.y + box.height) * image.height), image.height))
    return image.crop((left, top, right, bottom))


def _to_rgb(image: Image.Image) -> Image.Image:
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")
