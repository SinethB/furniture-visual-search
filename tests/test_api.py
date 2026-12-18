import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from service.api import create_app


@pytest.fixture(scope="module")
def client(tiny_engine, tiny_cfg):
    app = create_app(engine=tiny_engine, data_root=tiny_cfg["data"]["root"], max_upload_mb=0.5)
    with TestClient(app) as c:
        yield c


def _jpeg(color="red", size=(120, 90), fmt="JPEG", exif_orientation=None):
    img = Image.new("RGB", size, "white")
    img.paste(Image.new("RGB", (40, 40), color), (40, 25))
    buf = io.BytesIO()
    kwargs = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["index_size"]["vectors"] > 0 and body["model_version"]
    assert body["index_version"] == "test-index"


def test_search_response_shape(client):
    r = client.post("/search", files={"image": ("q.jpg", _jpeg(), "image/jpeg")}, data={"top_k": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["results"]) == 5 and body["latency_ms"] > 0 and body["query_id"]
    first = body["results"][0]
    assert set(first) >= {"product_id", "score", "category", "color", "material", "image_url"}
    assert len({res["product_id"] for res in body["results"]}) == 5  # product-level, no duplicates
    scores = [res["score"] for res in body["results"]]
    assert scores == sorted(scores, reverse=True)
    # catalogue images are served
    assert client.get(first["image_url"]).status_code == 200


def test_search_with_filters(client):
    r = client.post("/search", files={"image": ("q.png", _jpeg(fmt="PNG"), "image/png")},
                    data={"top_k": 3, "category": "chair"})
    assert r.status_code == 200
    assert all(res["category"] == "chair" for res in r.json()["results"])


def test_webp_and_exif_orientation(client):
    r = client.post("/search", files={"image": ("q.webp", _jpeg(fmt="WEBP"), "image/webp")})
    assert r.status_code == 200
    r = client.post("/search", files={"image": ("q.jpg", _jpeg(exif_orientation=6), "image/jpeg")})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "payload,code",
    [
        (b"not an image at all", 400),
        (_jpeg()[:200], 400),  # truncated JPEG
        (_jpeg(fmt="GIF"), 415),
        (b"", 400),
    ],
)
def test_bad_uploads(client, payload, code):
    r = client.post("/search", files={"image": ("x", payload, "application/octet-stream")})
    assert r.status_code == code, r.text


def test_too_large_and_bad_top_k(client):
    import numpy as np

    big = Image.fromarray(np.random.default_rng(0).integers(0, 255, (600, 600, 3), dtype=np.uint8))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    assert len(buf.getvalue()) > 0.5 * 1024 * 1024
    assert client.post("/search", files={"image": ("b.png", buf.getvalue(), "image/png")}).status_code == 413
    r = client.post("/search", files={"image": ("q.jpg", _jpeg(), "image/jpeg")}, data={"top_k": 0})
    assert r.status_code == 422


def test_filters_endpoint(client):
    body = client.get("/filters").json()
    assert "chair" in body["category"] and body["color"]
