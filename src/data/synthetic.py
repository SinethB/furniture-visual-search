"""A small synthetic furniture catalogue for offline demos and tests.

Each product is a procedurally drawn silhouette (chair, sofa, table, lamp, bed,
shelf) with its own colour and proportions. Its "views" are small variations
(scale, offset, mirror, lighting), mimicking ABO's multiple catalogue images on
a white studio background. This lets the full pipeline (train, index, evaluate,
serve) run without downloading ABO or a pretrained backbone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from src.attributes import COLOR_PALETTE

CATEGORIES = ["chair", "sofa", "table", "lamp", "bed", "shelf"]
MATERIAL_BY_CATEGORY = {
    "chair": ["wood", "metal", "fabric"],
    "sofa": ["fabric", "leather"],
    "table": ["wood", "glass", "metal"],
    "lamp": ["metal", "fabric"],
    "bed": ["wood", "fabric"],
    "shelf": ["wood", "metal"],
}


def _shade(rgb, f):
    return tuple(int(np.clip(c * f, 0, 255)) for c in rgb)


def draw_product(category: str, params: dict, size: int = 160) -> Image.Image:
    """Draw one item on a white canvas. ``params`` fixes the product's identity."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    s = size / 100.0
    c = params["rgb"]
    dark = _shade(c, 0.6)
    w, h = params["w"], params["h"]  # product proportions in [0.7, 1.3]
    leg = params["leg"]

    def R(x0, y0, x1, y1, fill):
        d.rectangle([x0 * s, y0 * s, x1 * s, y1 * s], fill=fill)

    if category == "chair":
        R(30, 15 + 10 * (1 - h), 34, 60, dark)  # back post
        R(30, 15 + 10 * (1 - h), 34 + 6 * w, 35, c)  # back rest
        R(30, 55, 30 + 40 * w, 62, c)  # seat
        R(31, 62, 34, 62 + 25 * leg, dark)
        R(27 + 40 * w, 62, 30 + 40 * w, 62 + 25 * leg, dark)
    elif category == "sofa":
        R(10, 30 + 10 * (1 - h), 90, 55, c)  # back
        R(8, 50, 92, 70, _shade(c, 0.85))  # seat
        R(5, 42, 18 * w, 72, dark)  # arms
        R(100 - 18 * w, 42, 95, 72, dark)
        R(12, 72, 16, 72 + 10 * leg, dark)
        R(84, 72, 88, 72 + 10 * leg, dark)
    elif category == "table":
        top = 40 + 10 * (1 - h)
        R(50 - 38 * w, top, 50 + 38 * w, top + 6, c)
        R(50 - 34 * w, top + 6, 50 - 30 * w, 90, dark)
        R(50 + 30 * w, top + 6, 50 + 34 * w, 90, dark)
        if params["variant"]:
            R(50 - 34 * w, 70, 50 + 34 * w, 73, dark)
    elif category == "lamp":
        shade_top = 15 + 10 * (1 - h)
        d.polygon(
            [((50 - 12 * w) * s, shade_top * s), ((50 + 12 * w) * s, shade_top * s),
             ((50 + 22 * w) * s, (shade_top + 25) * s), ((50 - 22 * w) * s, (shade_top + 25) * s)],
            fill=c,
        )
        R(48, shade_top + 25, 52, 85, dark)
        R(50 - 15 * w, 85, 50 + 15 * w, 90, dark)
    elif category == "bed":
        R(8, 30 + 15 * (1 - h), 18, 80, dark)  # headboard
        R(18, 52, 92, 70, c)  # mattress/frame
        R(18, 48, 40 * w, 55, (245, 245, 245))  # pillow
        R(88, 55, 92, 80, dark)
        R(20, 70, 24, 70 + 10 * leg, dark)
        R(84, 70, 88, 70 + 10 * leg, dark)
    elif category == "shelf":
        left, right = 50 - 25 * w, 50 + 25 * w
        R(left, 10, left + 4, 92, dark)
        R(right - 4, 10, right, 92, dark)
        n = 3 + params["variant"] + int(h > 1.0)
        for i in range(n):
            y = 12 + i * (78 / (n - 1)) if n > 1 else 50
            R(left, y, right, y + 4, c)
    else:
        raise ValueError(category)
    return img


def render_view(base: Image.Image, rng: np.random.Generator, size: int = 224) -> Image.Image:
    """A catalogue-style view: rescale, shift and optionally mirror on white."""
    img = base
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    scale = rng.uniform(0.8, 1.05)
    side = int(size * scale)
    img = img.resize((side, side), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    max_off = size - side
    off = (int(rng.integers(0, max_off + 1)), int(rng.integers(0, max_off + 1))) if max_off > 0 else (0, 0)
    canvas.paste(img, off)
    arr = np.asarray(canvas).astype(np.float32)
    non_white = (arr < 250).any(-1, keepdims=True)
    arr = np.where(non_white, arr * rng.uniform(0.92, 1.08), arr)  # lighting variation on the product
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_synthetic_catalogue(
    out_dir: str | Path,
    n_products: int = 240,
    views_per_product: int = 4,
    image_size: int = 224,
    seed: int = 0,
) -> pd.DataFrame:
    """Write images to ``out_dir/images`` and return the catalogue table."""
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    colors = list(COLOR_PALETTE)
    rows = []
    for i in range(n_products):
        category = CATEGORIES[i % len(CATEGORIES)]
        color = colors[int(rng.integers(len(colors)))]
        base_rgb = np.array(COLOR_PALETTE[color], dtype=float)
        rgb = tuple(int(v) for v in np.clip(base_rgb + rng.normal(0, 12, 3), 0, 255))
        params = {
            "rgb": rgb,
            "w": rng.uniform(0.7, 1.3),
            "h": rng.uniform(0.7, 1.3),
            "leg": rng.uniform(0.5, 1.2),
            "variant": int(rng.integers(0, 2)),
        }
        material = MATERIAL_BY_CATEGORY[category][int(rng.integers(len(MATERIAL_BY_CATEGORY[category])))]
        base = draw_product(category, params)
        pid = f"SYN{i:05d}"
        for v in range(views_per_product):
            image_id = f"{pid}_{v}"
            rel = Path("images") / f"{image_id}.jpg"
            render_view(base, rng, image_size).save(out_dir / rel, quality=92)
            rows.append(
                {
                    "product_id": pid,
                    "image_id": image_id,
                    "image_path": str(rel),
                    "category": category,
                    "color": color,
                    "material": material,
                    "style": "modern" if params["variant"] else "classic",
                    "name": f"{color.title()} {material} {category} #{i}",
                }
            )
    return pd.DataFrame(rows)
