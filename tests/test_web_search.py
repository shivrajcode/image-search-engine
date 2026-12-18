import io

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from image_search.api import create_app
from image_search.config import Settings
from image_search.engine import SearchEngine
from image_search.web_search import (
    MAX_UPLOAD_BYTES,
    LensWebSearch,
    WebSearchError,
    _encode_for_upload,
    parse_lens_response,
)

from .conftest import LABELS, FakeEmbedder, make_image, make_split_image

LENS_RESPONSE = {
    "search_metadata": {
        "status": "Success",
        "google_lens_url": "https://lens.google.com/uploadbyurl?url=x",
    },
    "visual_matches": [
        {
            "position": 1,
            "title": "Trail Runner 2 - Red",
            "link": "https://shop.example.com/trail-runner-2",
            "source": "Example Shop",
            "source_icon": "https://shop.example.com/icon.png",
            "thumbnail": "https://img.example.com/t1.jpg",
            "price": {"value": "$129.99*", "extracted_value": 129.99, "currency": "$"},
            "in_stock": True,
            "rating": 4.6,
            "reviews": 812,
        },
        {
            "position": 2,
            "title": "Review: the best red trail shoes",
            "link": "https://blog.example.org/review",
            "source": "Example Blog",
            "image": "https://img.example.com/full2.jpg",
        },
        {
            "position": 3,
            "title": "Marketplace listing",
            "link": "https://market.example.net/item/9",
            "price": "€95.00",
            "extracted_price": 95.0,
        },
        {"position": 4, "title": "Unsafe link", "link": "javascript:alert(1)"},
        {"position": 5, "link": "https://no-title.example.com"},
        "not an object",
    ],
    "related_content": [
        {"query": "Trail Runner 2", "link": "https://www.google.com/search?q=Trail+Runner+2"},
        {"query": "", "link": "https://www.google.com/search?q="},
    ],
}


def test_parse_splits_products_from_pages():
    result = parse_lens_response(LENS_RESPONSE)

    assert [p.title for p in result.products] == ["Trail Runner 2 - Red", "Marketplace listing"]
    shoe = result.products[0]
    assert (shoe.price.value, shoe.price.amount, shoe.price.currency) == ("$129.99*", 129.99, "$")
    assert (shoe.in_stock, shoe.rating, shoe.reviews) == (True, 4.6, 812)
    assert shoe.source == "Example Shop"
    listing = result.products[1]
    assert (listing.price.value, listing.price.amount) == ("€95.00", 95.0)

    assert [p.title for p in result.pages] == ["Review: the best red trail shoes"]
    assert result.pages[0].thumbnail == "https://img.example.com/full2.jpg"  # falls back to image
    assert result.pages[0].price is None

    assert [r.query for r in result.related] == ["Trail Runner 2"]
    assert result.google_lens_url == "https://lens.google.com/uploadbyurl?url=x"


def test_parse_tolerates_empty_and_malformed_payloads():
    for payload in ({}, {"visual_matches": "nope", "related_content": None}):
        result = parse_lens_response(payload)
        assert (result.products, result.pages, result.related) == ([], [], [])
        assert result.google_lens_url is None


def test_upload_encoding_fits_provider_limit():
    noisy = Image.effect_noise((3000, 2000), 100).convert("RGB")
    encoded = _encode_for_upload(noisy)
    assert len(encoded) <= MAX_UPLOAD_BYTES
    assert Image.open(io.BytesIO(encoded)).format == "JPEG"


class FakeSerpApi:
    """Records requests and answers like SerpApi's Image and Google Lens endpoints."""

    def __init__(self, search_status=200, search_body=None, upload_body=None):
        self.requests: list[httpx.Request] = []
        self.search_status = search_status
        self.search_body = LENS_RESPONSE if search_body is None else search_body
        self.upload_body = upload_body or {"image_id": "img-123"}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/image":
            return httpx.Response(200, json=self.upload_body)
        return httpx.Response(self.search_status, json=self.search_body)

    def client(self) -> LensWebSearch:
        return LensWebSearch("secret-key", transport=httpx.MockTransport(self))


def test_client_uploads_then_searches_with_image_id():
    fake = FakeSerpApi()
    result = fake.client().search(Image.new("RGB", (64, 64), "red"), cache_key="a")

    upload, search = fake.requests
    assert (upload.method, str(upload.url)) == ("POST", "https://serpapi.com/image")
    body = upload.read()
    assert b'name="api_key"' in body and b"secret-key" in body
    assert b'name="image"; filename="query.jpg"' in body

    assert search.method == "GET"
    assert search.url.path == "/search"
    params = dict(search.url.params)
    assert params == {
        "engine": "google_lens",
        "image_id": "img-123",
        "type": "all",
        "hl": "en",
        "country": "us",
        "api_key": "secret-key",
    }
    assert len(result.products) == 2


def test_repeat_queries_are_served_from_cache():
    fake = FakeSerpApi()
    client = fake.client()
    image = Image.new("RGB", (8, 8))
    first = client.search(image, cache_key="same")
    assert client.search(image, cache_key="same") is first
    assert len(fake.requests) == 2
    client.search(image, cache_key="other")
    assert len(fake.requests) == 4


def test_no_results_is_an_empty_result_not_an_error():
    fake = FakeSerpApi(
        search_body={"error": "Google Lens hasn't returned any results for this query."}
    )
    result = fake.client().search(Image.new("RGB", (8, 8)), cache_key="k")
    assert (result.products, result.pages, result.related) == ([], [], [])


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {"error": "Invalid API key."}),
        (200, {"error": "Your account has run out of searches."}),
    ],
)
def test_provider_errors_raise(status, body):
    fake = FakeSerpApi(search_status=status, search_body=body)
    with pytest.raises(WebSearchError, match=body["error"]):
        fake.client().search(Image.new("RGB", (8, 8)), cache_key="k")


def test_failed_upload_raises():
    fake = FakeSerpApi(upload_body={"error": "Invalid API key."})
    with pytest.raises(WebSearchError, match="upload failed"):
        fake.client().search(Image.new("RGB", (8, 8)), cache_key="k")


def test_network_errors_do_not_leak_the_api_key():
    def fail(request):
        raise httpx.ConnectError(f"cannot connect to {request.url}")

    client = LensWebSearch("secret-key", transport=httpx.MockTransport(fail))
    with pytest.raises(WebSearchError) as excinfo:
        client.search(Image.new("RGB", (8, 8)), cache_key="k")
    assert "secret-key" not in str(excinfo.value)


# -- API --------------------------------------------------------------------------------------


def make_client(settings, web):
    app = create_app(
        settings,
        engine_factory=lambda s: SearchEngine(s, FakeEmbedder(), LABELS),
        web_search_factory=lambda s: web,
    )
    return TestClient(app)


def test_web_endpoint_returns_products_pages_and_related(settings):
    fake = FakeSerpApi()
    with make_client(settings, fake.client()) as client:
        assert client.get("/api/health").json()["web_search"] is True
        response = client.post(
            "/api/search/web", files={"file": ("q.png", make_image("red"), "image/png")}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["products"][0] == {
        "title": "Trail Runner 2 - Red",
        "link": "https://shop.example.com/trail-runner-2",
        "source": "Example Shop",
        "source_icon": "https://shop.example.com/icon.png",
        "thumbnail": "https://img.example.com/t1.jpg",
        "price": {"value": "$129.99*", "amount": 129.99, "currency": "$"},
        "in_stock": True,
        "rating": 4.6,
        "reviews": 812,
    }
    assert [p["title"] for p in body["pages"]] == ["Review: the best red trail shoes"]
    assert body["related"][0]["query"] == "Trail Runner 2"
    assert body["google_lens_url"].startswith("https://lens.google.com/")


def test_web_endpoint_sends_only_the_selected_region(settings):
    fake = FakeSerpApi()
    with make_client(settings, fake.client()) as client:
        crop = {"crop_x": "0.5", "crop_y": "0", "crop_w": "0.5", "crop_h": "1"}
        query = {"file": ("q.png", make_split_image("red", "blue", size=(200, 100)), "image/png")}
        assert client.post("/api/search/web", files=query, data=crop).status_code == 200
        # The same image without the crop is a different query, not a cache hit.
        assert client.post("/api/search/web", files=query).status_code == 200

    uploads = [r for r in fake.requests if r.url.path == "/image"]
    assert len(uploads) == 2
    body = uploads[0].read()
    jpeg = body[body.index(b"\xff\xd8") : body.rindex(b"\xff\xd9") + 2]
    region = Image.open(io.BytesIO(jpeg)).convert("RGB")
    assert region.size == (100, 100)
    r, _g, b = region.getpixel((50, 50))
    assert b > 200 and r < 60  # the blue half only


def test_web_endpoint_maps_provider_errors_to_502(settings):
    fake = FakeSerpApi(search_status=401, search_body={"error": "Invalid API key."})
    with make_client(settings, fake.client()) as client:
        response = client.post(
            "/api/search/web", files={"file": ("q.png", make_image("red"), "image/png")}
        )
    assert response.status_code == 502
    assert "Invalid API key" in response.json()["detail"]


def test_web_endpoint_without_key_is_503(settings):
    with make_client(settings, None) as client:
        assert client.get("/api/health").json()["web_search"] is False
        response = client.post(
            "/api/search/web", files={"file": ("q.png", make_image("red"), "image/png")}
        )
    assert response.status_code == 503
    assert "IMAGE_SEARCH_SERPAPI_API_KEY" in response.json()["detail"]


def test_web_endpoint_rejects_invalid_images_before_calling_provider(settings):
    fake = FakeSerpApi()
    with make_client(settings, fake.client()) as client:
        response = client.post("/api/search/web", files={"file": ("q.png", b"nope", "image/png")})
    assert response.status_code == 422
    assert fake.requests == []


def test_settings_build_client_only_with_a_key(tmp_path):
    from image_search.api import build_web_search

    assert build_web_search(Settings(data_dir=tmp_path)) is None
    assert build_web_search(Settings(data_dir=tmp_path, serpapi_api_key="")) is None
    client = build_web_search(Settings(data_dir=tmp_path, serpapi_api_key="k"))
    assert isinstance(client, LensWebSearch)
    client.close()
    assert "k" not in repr(Settings(data_dir=tmp_path, serpapi_api_key="k").serpapi_api_key)
