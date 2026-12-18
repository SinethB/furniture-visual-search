"""Product-level train/val/test splits. Splitting by image would leak products."""

from __future__ import annotations

import numpy as np
import pandas as pd


def split_by_product(
    catalogue: pd.DataFrame,
    fractions: dict[str, float] | None = None,
    seed: int = 0,
    stratify_col: str | None = "category",
) -> pd.DataFrame:
    """Assign a ``split`` column so that every product lives in exactly one split."""
    fractions = fractions or {"train": 0.7, "val": 0.1, "test": 0.2}
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")
    rng = np.random.default_rng(seed)
    products = catalogue.drop_duplicates("product_id")[["product_id"] + ([stratify_col] if stratify_col else [])]
    groups = products.groupby(stratify_col) if stratify_col else [(None, products)]

    # Rounding is carried across categories so small categories do not all round
    # the same split down to zero products.
    assignment: dict[str, str] = {}
    names = list(fractions)
    cum_frac = np.cumsum([fractions[n] for n in names])
    seen = 0
    done = np.zeros(len(names), dtype=int)  # products assigned to each split so far
    for _, group in groups:
        ids = group["product_id"].to_numpy().copy()
        rng.shuffle(ids)
        seen += len(ids)
        target = np.diff(np.concatenate([[0], np.round(cum_frac * seen).astype(int)]))  # global per-split target
        counts = np.clip(target - done, 0, None)
        while counts.sum() > len(ids):  # trim the most over-served split
            counts[np.argmax(counts - target * len(ids) / seen)] -= 1
        counts[0] += len(ids) - counts.sum()  # leftovers go to train
        start = 0
        for name, c in zip(names, counts):
            for pid in ids[start : start + c]:
                assignment[pid] = name
            start += c
        done += counts
    out = catalogue.copy()
    out["split"] = out["product_id"].map(assignment)
    return out


def check_no_leakage(catalogue: pd.DataFrame) -> None:
    per_product = catalogue.groupby("product_id")["split"].nunique()
    leaked = per_product[per_product > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} products appear in more than one split")
