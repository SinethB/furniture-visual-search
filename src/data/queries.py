"""Query set construction (section 3.3).

Preference order per held-out product:
1. Real in-situ / lifestyle / phone photos listed in an optional CSV
   (``product_id,image_path``), for example a hand-collected sanity set.
2. Augmented catalogue views (crops, background swap, clutter, perspective,
   rotation, colour jitter, blur, JPEG).

The image used to make an augmented query is dropped from the searchable
catalogue in evaluation (``held_out_image_id``) so a query never matches its own
source pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.augment import AugmentConfig, QueryAugmenter


def build_query_set(
    catalogue: pd.DataFrame,
    data_root: str | Path,
    out_subdir: str = "queries",
    splits: tuple[str, ...] = ("val", "test"),
    queries_per_product: int = 1,
    lifestyle_csv: str | Path | None = None,
    augment: AugmentConfig | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    data_root = Path(data_root)
    out_dir = data_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    augmenter = QueryAugmenter(augment)

    lifestyle: dict[str, list[str]] = {}
    if lifestyle_csv and Path(lifestyle_csv).exists():
        ls = pd.read_csv(lifestyle_csv)
        for pid, path in zip(ls["product_id"], ls["image_path"]):
            lifestyle.setdefault(pid, []).append(path)

    rows = []
    products = catalogue[catalogue["split"].isin(splits)]
    for pid, group in products.groupby("product_id", sort=True):
        split = group["split"].iloc[0]
        category = group["category"].iloc[0]
        for q in range(queries_per_product):
            if pid in lifestyle and q < len(lifestyle[pid]):
                rows.append(
                    {"query_id": f"{pid}_q{q}", "product_id": pid, "image_path": lifestyle[pid][q],
                     "source": "lifestyle", "split": split, "category": category, "held_out_image_id": None}
                )
                continue
            src = group.iloc[int(rng.integers(len(group)))]
            img = Image.open(data_root / src["image_path"]).convert("RGB")
            q_img = augmenter(img, rng)
            rel = Path(out_subdir) / f"{pid}_q{q}.jpg"
            q_img.save(data_root / rel, quality=90)
            rows.append(
                {"query_id": f"{pid}_q{q}", "product_id": pid, "image_path": str(rel),
                 "source": "augmented", "split": split, "category": category,
                 "held_out_image_id": src["image_id"] if len(group) > 1 else None}
            )
    return pd.DataFrame(rows)
