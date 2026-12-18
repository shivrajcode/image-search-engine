"""Web visual search through Google Lens, using SerpApi (https://serpapi.com/google-lens-api).

A query image is uploaded to SerpApi's Image API, then searched with ``engine=google_lens``.
Matches that carry a price are shopping listings and are returned as places to buy.
"""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image

SERPAPI_UPLOAD_URL = "https://serpapi.com/image"
SERPAPI_SEARCH_URL = "https://serpapi.com/search"
# SerpApi's Image API accepts uploads up to 500 KB; stay safely below it.
MAX_UPLOAD_BYTES = 450 * 1024
_UPLOAD_SIZES = ((1280, 88), (1024, 85), (800, 80), (640, 75), (480, 70))
# Google Lens answers "no results" with an error message instead of an empty list.
_NO_RESULTS_MARKERS = ("hasn't returned any results", "has not returned any results")


class WebSearchError(RuntimeError):
    """The web search provider failed or rejected the request."""


@dataclass(frozen=True)
class Price:
    value: str
    """As Google displays it, e.g. ``"$129.99"``."""
    amount: float | None
    currency: str | None


@dataclass(frozen=True)
class WebMatch:
    title: str
    link: str
    source: str | None
    source_icon: str | None
    thumbnail: str | None
    price: Price | None
    in_stock: bool | None
    rating: float | None
    reviews: int | None

    @property
    def is_product(self) -> bool:
        return self.price is not None


@dataclass(frozen=True)
class RelatedSearch:
    query: str
    link: str | None
    thumbnail: str | None


@dataclass(frozen=True)
class WebSearchResult:
    products: list[WebMatch]
    """Matches offered for sale, in Google's order."""
    pages: list[WebMatch]
    """Other pages showing visually matching images."""
    related: list[RelatedSearch]
    """What Google thinks the image shows, as searches."""
    google_lens_url: str | None
    """The same search on Google Lens, for the user to open."""


class LensWebSearch:
    def __init__(
        self,
        api_key: str,
        *,
        language: str = "en",
        country: str = "us",
        timeout: float = 30.0,
        cache_size: int = 256,
        cache_ttl: float = 3600.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("a SerpApi API key is required")
        self._api_key = api_key
        self._language = language
        self._country = country
        self._client = httpx.Client(
            timeout=timeout, transport=transport, headers={"User-Agent": "image-search-engine"}
        )
        self._cache: OrderedDict[str, tuple[float, WebSearchResult]] = OrderedDict()
        self._cache_size = cache_size
        self._cache_ttl = cache_ttl
        self._cache_lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def search(self, image: Image.Image, cache_key: str) -> WebSearchResult:
        """Search the web for ``image``. Repeat searches with the same key are served from cache.

        Every uncached call is billed by SerpApi, so ``cache_key`` must identify the exact
        query (image bytes plus any crop).
        """
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        image_id = self._upload(_encode_for_upload(image))
        payload = self._get_json(
            SERPAPI_SEARCH_URL,
            {
                "engine": "google_lens",
                "image_id": image_id,
                "type": "all",
                "hl": self._language,
                "country": self._country,
                "api_key": self._api_key,
            },
        )
        result = parse_lens_response(payload)
        self._cache_put(cache_key, result)
        return result

    # -- HTTP -------------------------------------------------------------------------------

    def _upload(self, jpeg: bytes) -> str:
        try:
            response = self._client.post(
                SERPAPI_UPLOAD_URL,
                data={"api_key": self._api_key},
                files={"image": ("query.jpg", jpeg, "image/jpeg")},
            )
        except httpx.HTTPError as exc:
            # The exception text may contain the request URL, which carries the API key.
            raise WebSearchError(
                f"could not reach the web search provider ({type(exc).__name__})"
            ) from exc
        body = _json_body(response)
        image_id = body.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise WebSearchError(_error_message(body, response, "image upload failed"))
        return image_id

    def _get_json(self, url: str, params: dict[str, str]) -> dict[str, Any]:
        try:
            response = self._client.get(url, params=params)
        except httpx.HTTPError as exc:
            # The exception text may contain the request URL, which carries the API key.
            raise WebSearchError(
                f"could not reach the web search provider ({type(exc).__name__})"
            ) from exc
        body = _json_body(response)
        error = body.get("error")
        if isinstance(error, str) and any(m in error.lower() for m in _NO_RESULTS_MARKERS):
            return {}
        if response.status_code != 200 or error:
            raise WebSearchError(_error_message(body, response, "web search failed"))
        return body

    # -- cache ------------------------------------------------------------------------------

    def _cache_get(self, key: str) -> WebSearchResult | None:
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            stored_at, result = entry
            if time.monotonic() - stored_at > self._cache_ttl:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return result

    def _cache_put(self, key: str, result: WebSearchResult) -> None:
        with self._cache_lock:
            self._cache[key] = (time.monotonic(), result)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)


# -- response parsing ---------------------------------------------------------------------


def parse_lens_response(payload: dict[str, Any]) -> WebSearchResult:
    """Turn a SerpApi Google Lens response into a :class:`WebSearchResult`.

    The response is third-party data, so every field is optional and type-checked, and only
    http(s) links are kept.
    """
    products: list[WebMatch] = []
    pages: list[WebMatch] = []
    for item in _list_of_dicts(payload.get("visual_matches")):
        match = _parse_match(item)
        if match is not None:
            (products if match.is_product else pages).append(match)

    related = []
    for item in _list_of_dicts(payload.get("related_content")):
        query = _text(item.get("query"))
        if query:
            related.append(
                RelatedSearch(
                    query=query,
                    link=_http_url(item.get("link")),
                    thumbnail=_http_url(item.get("thumbnail")),
                )
            )

    metadata = payload.get("search_metadata")
    lens_url = _http_url(metadata.get("google_lens_url")) if isinstance(metadata, dict) else None
    return WebSearchResult(
        products=products, pages=pages, related=related, google_lens_url=lens_url
    )


def _parse_match(item: dict[str, Any]) -> WebMatch | None:
    title = _text(item.get("title"))
    link = _http_url(item.get("link"))
    if not title or not link:
        return None
    return WebMatch(
        title=title,
        link=link,
        source=_text(item.get("source")),
        source_icon=_http_url(item.get("source_icon")),
        thumbnail=_http_url(item.get("thumbnail")) or _http_url(item.get("image")),
        price=_parse_price(item),
        in_stock=item.get("in_stock") if isinstance(item.get("in_stock"), bool) else None,
        rating=_number(item.get("rating")),
        reviews=int(r) if (r := _number(item.get("reviews"))) is not None else None,
    )


def _parse_price(item: dict[str, Any]) -> Price | None:
    raw = item.get("price")
    if isinstance(raw, dict):  # visual matches: {"value", "extracted_value", "currency"}
        value = _text(raw.get("value"))
        amount = _number(raw.get("extracted_value"))
        currency = _text(raw.get("currency"))
    elif isinstance(raw, str):  # exact matches: "price" string + "extracted_price"
        value = _text(raw)
        amount = _number(item.get("extracted_price"))
        currency = None
    else:
        return None
    if not value and amount is None:
        return None
    return Price(value=value or f"{amount:g}", amount=amount, currency=currency)


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _http_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    parsed = urlparse(value)
    return value if parsed.scheme in ("http", "https") and parsed.netloc else None


def _json_body(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _error_message(body: dict[str, Any], response: httpx.Response, fallback: str) -> str:
    error = body.get("error")
    detail = error if isinstance(error, str) and error else f"HTTP {response.status_code}"
    return f"{fallback}: {detail}"


def _encode_for_upload(image: Image.Image) -> bytes:
    """JPEG-encode ``image``, shrinking it until it fits the provider's upload limit."""
    for max_side, quality in _UPLOAD_SIZES:
        resized = image.copy()
        resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        resized.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
        if buffer.tell() <= MAX_UPLOAD_BYTES:
            return buffer.getvalue()
    raise WebSearchError("image could not be compressed below the upload limit")
