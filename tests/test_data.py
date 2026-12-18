import numpy as np
import pandas as pd
from PIL import Image

from src.attributes import normalize_category, normalize_color, normalize_material
from src.data.abo import parse_listing
from src.data.augment import QueryAugmenter
from src.data.splits import check_no_leakage, split_by_product


def test_attribute_normalisation():
    assert normalize_color("Dark Grey") == "grey"
    assert normalize_color("Espresso") == "brown"
    assert normalize_color("Off-White") == "white"
    assert normalize_color("") is None
    assert normalize_material("Solid Oak Wood") == "wood"
    assert normalize_material("Faux Leather") == "leather"
    assert normalize_material("Velvet") == "fabric"
    assert normalize_category("SOFA") == "sofa"
    assert normalize_category("SHOES") is None


def test_parse_abo_listing():
    item = {
        "item_id": "B07XYZ",
        "product_type": [{"value": "SOFA"}],
        "color": [{"language_tag": "en_US", "value": "Charcoal", "standardized_values": ["Grey"]}],
        "material": [{"language_tag": "de_DE", "value": "Stoff"}, {"language_tag": "en_US", "value": "Polyester"}],
        "item_name": [{"language_tag": "en_US", "value": "Nice sofa"}],
        "main_image_id": "img1",
        "other_image_id": ["img2", "img1"],
    }
    rec = parse_listing(item)
    assert rec["category"] == "sofa" and rec["color"] == "grey" and rec["material"] == "fabric"
    assert rec["image_ids"] == ["img1", "img2"]
    assert parse_listing({**item, "product_type": [{"value": "SHOES"}]}) is None


def test_split_by_product_has_no_leakage():
    rows = [{"product_id": f"p{i}", "image_id": f"p{i}_{v}", "category": ["a", "b"][i % 2]}
            for i in range(200) for v in range(3)]
    df = split_by_product(pd.DataFrame(rows), seed=1)
    check_no_leakage(df)
    shares = df.drop_duplicates("product_id")["split"].value_counts(normalize=True)
    assert abs(shares["train"] - 0.7) < 0.02 and abs(shares["test"] - 0.2) < 0.02
    # deterministic given the seed
    assert (split_by_product(pd.DataFrame(rows), seed=1)["split"] == df["split"]).all()


def test_augmenter_is_deterministic_and_changes_image():
    img = Image.new("RGB", (128, 128), "white")
    img.paste((200, 30, 30), (40, 40, 90, 100))
    a = QueryAugmenter()(img, np.random.default_rng(3))
    b = QueryAugmenter()(img, np.random.default_rng(3))
    assert a.size == img.size and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(img))


def test_prepared_dataset(tiny_cfg):
    from pathlib import Path

    root = Path(tiny_cfg["data"]["root"])
    cat = pd.read_csv(root / "processed" / "catalogue.csv")
    q = pd.read_csv(root / "processed" / "queries.csv")
    check_no_leakage(cat)
    assert set(q["split"]) <= {"val", "test"}
    train_products = set(cat.loc[cat["split"] == "train", "product_id"])
    assert not train_products & set(q["product_id"])  # queries never come from training products
    assert (root / "processed" / "data_report.md").exists()
