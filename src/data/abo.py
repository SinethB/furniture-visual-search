"""Amazon Berkeley Objects (ABO) download and parsing.

ABO (https://amazon-berkeley-objects.s3.amazonaws.com/index.html) is released
under CC BY-NC 4.0: check the licence before publishing images or a demo.

Layout after extraction under ``<raw_dir>``::

    listings/metadata/listings_*.json.gz   # one JSON object per line
    images/metadata/images.csv.gz          # image_id,height,width,path
    images/small/<path>                    # max 256px images
"""

from __future__ import annotations

import gzip
import json
import logging
import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from src.attributes import normalize_category, normalize_color, normalize_material

log = logging.getLogger(__name__)

ABO_BASE = "https://amazon-berkeley-objects.s3.amazonaws.com/archives"
ARCHIVES = {
    "listings": f"{ABO_BASE}/abo-listings.tar",
    "images": f"{ABO_BASE}/abo-images-small.tar",
}


def download_abo(raw_dir: str | Path, parts: tuple[str, ...] = ("listings", "images")) -> None:
    """Download and extract ABO archives (listings ~80 MB, small images ~3 GB)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for part in parts:
        marker = raw_dir / f".{part}_done"
        if marker.exists():
            log.info("ABO %s already present", part)
            continue
        url = ARCHIVES[part]
        tar_path = raw_dir / Path(url).name
        if not tar_path.exists():
            log.info("Downloading %s", url)
            urllib.request.urlretrieve(url, tar_path)
        log.info("Extracting %s", tar_path)
        with tarfile.open(tar_path) as tar:
            tar.extractall(raw_dir, filter="data")
        marker.touch()


def _english_value(entries: list[dict] | None) -> str | None:
    """ABO multilingual fields are lists of {language_tag, value}; prefer English."""
    if not entries:
        return None
    for e in entries:
        if str(e.get("language_tag", "")).startswith("en"):
            return e.get("value")
    return entries[0].get("value")


def _color_value(entries: list[dict] | None) -> str | None:
    if not entries:
        return None
    for e in entries:
        std = e.get("standardized_values")
        if std:
            return std[0]
    return _english_value(entries)


def iter_listings(raw_dir: str | Path) -> Iterator[dict]:
    files = sorted(Path(raw_dir, "listings", "metadata").glob("listings_*.json.gz"))
    if not files:
        raise FileNotFoundError(f"No ABO listings found under {raw_dir}/listings/metadata")
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def parse_listing(item: dict) -> dict | None:
    """Turn one ABO listing into a flat product record, or None if not furniture."""
    product_types = item.get("product_type") or []
    ptype = product_types[0].get("value") if product_types else None
    category = normalize_category(ptype)
    if category is None:
        return None
    image_ids = []
    if item.get("main_image_id"):
        image_ids.append(item["main_image_id"])
    image_ids += [i for i in item.get("other_image_id") or [] if i not in image_ids]
    if not image_ids:
        return None
    raw_color = _color_value(item.get("color"))
    raw_material = _english_value(item.get("material"))
    return {
        "product_id": item["item_id"],
        "category": category,
        "color": normalize_color(raw_color),
        "material": normalize_material(raw_material),
        "style": _english_value(item.get("style")),
        "name": _english_value(item.get("item_name")),
        "image_ids": image_ids,
    }


def build_abo_catalogue(
    raw_dir: str | Path,
    max_products: int | None = 10_000,
    min_products_per_category: int = 50,
    max_images_per_product: int = 8,
    min_images_per_product: int = 2,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a one-row-per-image catalogue table from extracted ABO files.

    Products with fewer than ``min_images_per_product`` views are dropped (each
    product needs positives for metric learning), as are rare categories.
    """
    raw_dir = Path(raw_dir)
    images = pd.read_csv(raw_dir / "images" / "metadata" / "images.csv.gz")
    image_paths = dict(zip(images["image_id"], images["path"]))

    products: dict[str, dict] = {}
    for item in iter_listings(raw_dir):
        rec = parse_listing(item)
        if rec is None or rec["product_id"] in products:
            continue
        rec["image_ids"] = [i for i in rec["image_ids"] if i in image_paths][:max_images_per_product]
        if len(rec["image_ids"]) >= min_images_per_product:
            products[rec["product_id"]] = rec

    prod_df = pd.DataFrame(products.values())
    if prod_df.empty:
        raise ValueError("No furniture products found in ABO listings")
    counts = prod_df["category"].value_counts()
    keep = counts[counts >= min_products_per_category].index
    prod_df = prod_df[prod_df["category"].isin(keep)]
    if max_products and len(prod_df) > max_products:
        # Stratified sample so every kept category stays represented.
        frac = max_products / len(prod_df)
        prod_df = prod_df.groupby("category", group_keys=False).apply(
            lambda g: g.sample(max(min_products_per_category, int(round(len(g) * frac))), random_state=seed)
            if len(g) > min_products_per_category
            else g
        )
    log.info("ABO subset: %d products, %d categories", len(prod_df), prod_df["category"].nunique())

    rows = []
    for rec in prod_df.to_dict("records"):
        for image_id in rec["image_ids"]:
            rows.append(
                {
                    "product_id": rec["product_id"],
                    "image_id": image_id,
                    "image_path": f"raw/images/small/{image_paths[image_id]}",
                    "category": rec["category"],
                    "color": rec["color"],
                    "material": rec["material"],
                    "style": rec["style"],
                    "name": rec["name"],
                }
            )
    return pd.DataFrame(rows)
