import pytest
from fastapi.testclient import TestClient

from image_search.api import create_app
from image_search.engine import SearchEngine

from .conftest import LABELS, FakeEmbedder, make_image, make_split_image


@pytest.fixture
def client(settings):
    app = create_app(settings, engine_factory=lambda s: SearchEngine(s, FakeEmbedder(), LABELS))
    with TestClient(app) as test_client:
        yield test_client


def upload(client, color, **form):
    response = client.post(
        "/api/images", files={"file": ("item.png", make_image(color), "image/png")}, data=form
    )
    assert response.status_code == 201, response.text
    return response.json()["image"]


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "fake/1"
    assert body["images"] == 0


def test_add_image_and_duplicate(client):
    image = upload(
        client, "red", title="Red mug", source_url="https://x.example/mug", tags="Mug, red"
    )
    assert image["title"] == "Red mug"
    assert image["tags"] == ["mug", "red"]
    assert image["original_name"] == "item.png"
    assert image["url"].startswith("/files/")

    again = client.post("/api/images", files={"file": ("copy.png", make_image("red"), "image/png")})
    assert again.status_code == 200
    assert again.json() == {"image": image, "created": False}

    stored = client.get(image["url"])
    assert stored.status_code == 200
    assert stored.content == make_image("red")
    assert stored.headers["x-content-type-options"] == "nosniff"


def test_add_rejects_bad_input(client):
    bad_file = client.post("/api/images", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad_file.status_code == 422
    bad_url = client.post(
        "/api/images",
        files={"file": ("x.png", make_image("red"), "image/png")},
        data={"source_url": "javascript:alert(1)"},
    )
    assert bad_url.status_code == 422
    assert client.get("/api/health").json()["images"] == 0


def test_upload_size_limit(settings):
    settings.max_upload_bytes = 100
    app = create_app(settings, engine_factory=lambda s: SearchEngine(s, FakeEmbedder(), LABELS))
    with TestClient(app) as small_client:
        response = small_client.post(
            "/api/images", files={"file": ("x.png", make_image(size=(200, 200)), "image/png")}
        )
    assert response.status_code == 413


def test_search_by_image(client):
    red, blue = upload(client, "red"), upload(client, "blue")
    response = client.post(
        "/api/search/image", files={"file": ("q.png", make_image("red"), "image/png")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["image"]["id"] == red["id"]
    assert body["results"][0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert body["labels"][0]["label"] == "red"

    region = client.post(
        "/api/search/image",
        files={"file": ("q.png", make_split_image("red", "blue"), "image/png")},
        data={"crop_x": "0.5", "crop_y": "0", "crop_w": "0.5", "crop_h": "1", "k": "1"},
    ).json()
    assert [r["image"]["id"] for r in region["results"]] == [blue["id"]]


@pytest.mark.parametrize(
    "crop",
    [
        {"crop_x": "0.1"},
        {"crop_x": "0.8", "crop_y": "0", "crop_w": "0.5", "crop_h": "0.5"},
        {"crop_x": "0", "crop_y": "0", "crop_w": "0", "crop_h": "0.5"},
    ],
)
def test_search_rejects_bad_regions(client, crop):
    response = client.post(
        "/api/search/image",
        files={"file": ("q.png", make_image("red"), "image/png")},
        data=crop,
    )
    assert response.status_code == 422


def test_search_by_text(client):
    green = upload(client, "green")
    upload(client, "blue")
    body = client.get("/api/search/text", params={"q": "green bottle", "k": 1}).json()
    assert [r["image"]["id"] for r in body["results"]] == [green["id"]]
    assert client.get("/api/search/text", params={"q": ""}).status_code == 422
    assert client.get("/api/search/text", params={"q": "   "}).status_code == 422


def test_list_get_similar_delete(client):
    red, blue = upload(client, "red"), upload(client, "blue")

    listing = client.get("/api/images", params={"limit": 1}).json()
    assert listing["total"] == 2
    assert [i["id"] for i in listing["items"]] == [blue["id"]]

    assert client.get(f"/api/images/{red['id']}").json() == red
    assert client.get("/api/images/999").status_code == 404

    similar = client.get(f"/api/images/{red['id']}/similar").json()
    assert [r["image"]["id"] for r in similar["results"]] == [blue["id"]]
    assert client.get("/api/images/999/similar").status_code == 404

    assert client.delete(f"/api/images/{red['id']}").status_code == 204
    assert client.delete(f"/api/images/{red['id']}").status_code == 404
    assert client.get(red["url"]).status_code == 404
    assert client.get("/api/health").json()["images"] == 1


def test_serves_web_ui(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<title>Image Search</title>" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
