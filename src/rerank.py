"""Attribute re-ranking (section 7).

    score = w_v * visual + w_c * color_match + w_m * material_match + w_t * category_match

- ``color_match``: share of the query's dominant-colour distribution (central,
  foreground pixels) that falls on the candidate's catalogue colour.
- ``material_match`` / ``category_match``: 1/0 against a user filter when one is
  given, otherwise the probability from a nearest-centroid classifier on the
  query embedding (centroids are computed from the catalogue at index time).

Weights are tuned on the validation split (``src.eval --tune``). If attribute
signals do not help, tuning returns zero weights and attributes are used only as
hard user filters.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from src.attributes import COLOR_PALETTE, COLORS

_PALETTE = np.array([COLOR_PALETTE[c] for c in COLORS], dtype=np.float32)


@dataclass
class RerankWeights:
    visual: float = 1.0
    color: float = 0.0
    material: float = 0.0
    category: float = 0.0

    @property
    def is_visual_only(self) -> bool:
        return self.color == 0 and self.material == 0 and self.category == 0

    def to_dict(self) -> dict:
        return asdict(self)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) -> CIE Lab, so colour distances roughly match perception."""
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


_PALETTE_LAB = _rgb_to_lab(_PALETTE)


def color_distribution(img: Image.Image, central: float = 0.6, bg_tolerance: float = 18.0,
                       max_side: int = 96) -> np.ndarray:
    """Distribution over ``COLORS`` of the central region's foreground pixels.

    The background colour is estimated from the image border; pixels close to it
    (in Lab) are ignored, which approximates segmentation for both studio shots
    and plain-wall photos without a segmentation model.
    """
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    lab = _rgb_to_lab(arr)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    mh, mw = int(h * (1 - central) / 2), int(w * (1 - central) / 2)
    centre = lab[mh : h - mh or None, mw : w - mw or None].reshape(-1, 3)
    fg = centre[np.linalg.norm(centre - bg, axis=1) > bg_tolerance]
    if len(fg) < 0.05 * len(centre):  # nothing stands out: fall back to the whole centre
        fg = centre
    nearest = np.argmin(((fg[:, None, :] - _PALETTE_LAB[None]) ** 2).sum(-1), axis=1)
    hist = np.bincount(nearest, minlength=len(COLORS)).astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def dominant_color(img: Image.Image) -> str:
    return COLORS[int(np.argmax(color_distribution(img)))]


def centroid_probs(query_emb: np.ndarray, labels: list[str], vectors: np.ndarray, temperature: float = 0.05
                   ) -> dict[str, float]:
    logits = vectors @ query_emb / temperature
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    return dict(zip(labels, p.tolist()))


@dataclass
class QuerySignals:
    """Everything the re-ranker knows about one query, computed once."""

    color_dist: np.ndarray | None = None
    category_probs: dict[str, float] | None = None
    material_probs: dict[str, float] | None = None
    category_filter: str | None = None
    material_filter: str | None = None


def query_signals(img: Image.Image | None, emb: np.ndarray, centroids: dict, category: str | None = None,
                  material: str | None = None, color_dist: np.ndarray | None = None) -> QuerySignals:
    if color_dist is None and img is not None:
        color_dist = color_distribution(img)
    cat_probs = centroid_probs(emb, *centroids["category"]) if "category" in centroids else None
    mat_probs = centroid_probs(emb, *centroids["material"]) if "material" in centroids else None
    return QuerySignals(color_dist, cat_probs, mat_probs, category, material)


def attribute_scores(sig: QuerySignals, cand_color: str, cand_material: str, cand_category: str
                     ) -> tuple[float, float, float]:
    color = 0.0
    if sig.color_dist is not None and cand_color in COLOR_PALETTE:
        # normalise by the query's top colour so a perfect match scores 1
        color = float(sig.color_dist[COLORS.index(cand_color)] / max(sig.color_dist.max(), 1e-6))
    if sig.material_filter:
        material = float(cand_material == sig.material_filter)
    else:
        material = (sig.material_probs or {}).get(cand_material, 0.0)
    if sig.category_filter:
        category = float(cand_category == sig.category_filter)
    else:
        category = (sig.category_probs or {}).get(cand_category, 0.0)
    return color, material, category


def rerank(candidates: list[dict], sig: QuerySignals, weights: RerankWeights) -> list[dict]:
    """``candidates``: dicts with visual, color, material, category. Returns sorted copies with scores."""
    out = []
    for c in candidates:
        cs, ms, ts = attribute_scores(sig, c.get("color", ""), c.get("material", ""), c.get("category", ""))
        score = weights.visual * c["visual"] + weights.color * cs + weights.material * ms + weights.category * ts
        out.append({**c, "score": score, "color_match": cs, "material_match": ms, "category_match": ts})
    out.sort(key=lambda r: r["score"], reverse=True)
    return out


def weight_grid(values=(0.0, 0.02, 0.05, 0.1, 0.2)) -> list[RerankWeights]:
    return [RerankWeights(1.0, c, m, t) for c, m, t in itertools.product(values, repeat=3)]
