import numpy as np
import pandas as pd
from PIL import Image

from src.index import CatalogueIndex
from src.rerank import QuerySignals, RerankWeights, color_distribution, dominant_color, rerank


def _toy_index():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(9, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    meta = pd.DataFrame({
        "product_id": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
        "image_id": [f"i{i}" for i in range(9)],
        "image_path": [f"img/{i}.jpg" for i in range(9)],
        "category": ["sofa"] * 3 + ["chair"] * 3 + ["sofa"] * 3,
        "color": ["grey"] * 3 + ["red"] * 3 + ["blue"] * 3,
        "material": ["fabric"] * 9,
        "style": [""] * 9,
        "name": [""] * 9,
    })
    return CatalogueIndex.build(vecs, meta, {"version": "t"}), vecs


def test_index_self_search_and_grouping():
    index, vecs = _toy_index()
    scores, ids = index.search_images(vecs[4:5], 9)
    assert ids[0, 0] == 4 and scores[0, 0] > 0.999
    cands = index.group_by_product(scores[0], ids[0])
    assert cands[0].product_id == "b" and len(cands) == 3
    assert [c.visual for c in cands] == sorted([c.visual for c in cands], reverse=True)
    # excluding the exact image still finds the product through its other views
    cands = index.group_by_product(scores[0], ids[0], exclude_rows={4})
    assert all(c.row != 4 for c in cands)


def test_index_filters_and_roundtrip(tmp_path):
    index, vecs = _toy_index()
    allowed = index.allowed_rows({"category": "sofa", "color": None})
    _, ids = index.search_images(vecs[4:5], 9, allowed)
    assert set(ids[0]) <= {0, 1, 2, 6, 7, 8}
    index.save(tmp_path)
    loaded = CatalogueIndex.load(tmp_path)
    assert len(loaded) == 9 and loaded.version == "t"
    assert set(loaded.centroids) >= {"category", "color"}
    s1, i1 = index.search_images(vecs[:2], 3)
    s2, i2 = loaded.search_images(vecs[:2], 3)
    assert np.array_equal(i1, i2) and np.allclose(s1, s2)


def test_dominant_color_ignores_background():
    img = Image.new("RGB", (100, 100), (245, 245, 245))
    img.paste((180, 35, 35), (30, 30, 70, 70))
    assert dominant_color(img) == "red"
    wall = Image.new("RGB", (100, 100), (60, 130, 70))  # green wall
    wall.paste((45, 80, 165), (25, 25, 75, 75))  # blue chair
    assert dominant_color(wall) == "blue"
    assert np.isclose(color_distribution(img).sum(), 1.0)


def test_rerank_uses_attributes():
    cands = [
        {"product_id": "x", "visual": 0.80, "color": "grey", "material": "fabric", "category": "sofa"},
        {"product_id": "y", "visual": 0.78, "color": "red", "material": "fabric", "category": "sofa"},
    ]
    dist = np.zeros(12, dtype=np.float32)
    dist[5] = 1.0  # all red
    sig = QuerySignals(color_dist=dist)
    assert rerank(cands, sig, RerankWeights())[0]["product_id"] == "x"
    assert rerank(cands, sig, RerankWeights(color=0.1))[0]["product_id"] == "y"
