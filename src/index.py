"""Offline step 3: embed every catalogue image and build the FAISS index (section 6).

    python -m src.index --config configs/e4_lora_triplet_hard.yaml

Writes ``<out_dir>/``: ``index.faiss`` (inner product on L2-normalised vectors =
cosine), ``embeddings.npy`` (float32), ``meta.csv`` (vector id -> product id,
image id, metadata), ``centroids.npz`` (attribute centroids for the re-ranker)
and ``manifest.json`` (versions, sizes).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

META_COLUMNS = ["product_id", "image_id", "image_path", "category", "color", "material", "style", "name"]


@dataclass
class Candidate:
    product_id: str
    visual: float  # best image cosine similarity for this product
    row: int  # vector id of the best-matching image


class CatalogueIndex:
    def __init__(self, index: faiss.Index, embeddings: np.ndarray, meta: pd.DataFrame, manifest: dict,
                 centroids: dict[str, tuple[list[str], np.ndarray]] | None = None):
        if index.ntotal != len(meta) or len(embeddings) != len(meta):
            raise ValueError("Index, embeddings and metadata sizes differ")
        self.index = index
        self.embeddings = embeddings
        self.meta = meta.reset_index(drop=True)
        self.manifest = manifest
        self.centroids = centroids or {}
        self._image_row = {iid: i for i, iid in enumerate(self.meta["image_id"])}
        self._product_rows = self.meta.groupby("product_id").indices
        self.products = self.meta.drop_duplicates("product_id").set_index("product_id")

    # ---------- construction ----------
    @classmethod
    def build(cls, embeddings: np.ndarray, meta: pd.DataFrame, manifest: dict | None = None,
              kind: str = "flat", hnsw_m: int = 32) -> "CatalogueIndex":
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = embeddings.shape[1]
        if kind == "flat":
            index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        else:
            raise ValueError(f"Unknown index kind {kind!r}")
        index.add(embeddings)
        meta = meta.reset_index(drop=True)
        manifest = dict(manifest or {})
        manifest.update({"dim": dim, "n_vectors": int(len(meta)), "n_products": int(meta["product_id"].nunique()),
                         "index_kind": kind})
        centroids = compute_attribute_centroids(embeddings, meta)
        return cls(index, embeddings, meta, manifest, centroids)

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        np.save(out_dir / "embeddings.npy", self.embeddings)
        self.meta.to_csv(out_dir / "meta.csv", index=False)
        np.savez(out_dir / "centroids.npz",
                 **{f"{k}__labels": np.array(v[0]) for k, v in self.centroids.items()},
                 **{f"{k}__vectors": v[1] for k, v in self.centroids.items()})
        (out_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2))

    @classmethod
    def load(cls, out_dir: str | Path) -> "CatalogueIndex":
        out_dir = Path(out_dir)
        index = faiss.read_index(str(out_dir / "index.faiss"))
        embeddings = np.load(out_dir / "embeddings.npy")
        meta = pd.read_csv(out_dir / "meta.csv", dtype=str, keep_default_na=False)
        manifest = json.loads((out_dir / "manifest.json").read_text())
        centroids = {}
        cpath = out_dir / "centroids.npz"
        if cpath.exists():
            z = np.load(cpath, allow_pickle=False)
            for key in {k.split("__")[0] for k in z.files}:
                centroids[key] = ([str(x) for x in z[f"{key}__labels"]], z[f"{key}__vectors"])
        return cls(index, embeddings, meta, manifest, centroids)

    # ---------- search ----------
    def __len__(self) -> int:
        return len(self.meta)

    @property
    def version(self) -> str:
        return self.manifest.get("version", "unversioned")

    def allowed_rows(self, filters: dict[str, str | None] | None) -> np.ndarray | None:
        """Row ids matching all non-empty attribute filters, or None for no filter."""
        active = {k: v for k, v in (filters or {}).items() if v}
        if not active:
            return None
        mask = np.ones(len(self.meta), dtype=bool)
        for col, value in active.items():
            mask &= self.meta[col].astype(str).str.lower().to_numpy() == str(value).lower()
        return np.flatnonzero(mask)

    def search_images(self, queries: np.ndarray, n: int, allowed: np.ndarray | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        n = min(n, len(self) if allowed is None else len(allowed))
        if n == 0:
            return np.zeros((len(queries), 0), np.float32), np.zeros((len(queries), 0), np.int64)
        params = None
        if allowed is not None:
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed.astype(np.int64)))
        return self.index.search(queries, n, params=params)

    def group_by_product(self, scores: np.ndarray, ids: np.ndarray, exclude_rows: set[int] | None = None
                         ) -> list[Candidate]:
        """Collapse an image ranking to products, keeping each product's best image score."""
        seen: dict[str, Candidate] = {}
        for s, i in zip(scores, ids):
            if i < 0 or (exclude_rows and int(i) in exclude_rows):
                continue
            pid = self.meta.at[int(i), "product_id"]
            if pid not in seen:
                seen[pid] = Candidate(pid, float(s), int(i))
        return list(seen.values())  # already sorted by visual score

    def row_of(self, image_id: str) -> int | None:
        return self._image_row.get(image_id)

    def product_rows(self, product_id: str) -> np.ndarray:
        return self._product_rows.get(product_id, np.array([], dtype=int))


def compute_attribute_centroids(embeddings: np.ndarray, meta: pd.DataFrame,
                                columns=("category", "material", "color")) -> dict:
    """Per-attribute mean embeddings: a lightweight nearest-centroid classifier head."""
    out = {}
    for col in columns:
        if col not in meta:
            continue
        values = meta[col].astype(str)
        labels = sorted(v for v in values.unique() if v and v not in ("nan", "None"))
        if len(labels) < 2:
            continue
        vecs = np.stack([embeddings[(values == lab).to_numpy()].mean(0) for lab in labels])
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
        out[col] = (labels, vecs.astype(np.float32))
    return out


def build_index_from_config(cfg: dict, embedder=None) -> CatalogueIndex:
    from src.models.embedder import Embedder, file_version, spec_from_config

    data_root = Path(cfg["data"]["root"])
    catalogue = pd.read_csv(data_root / "processed" / "catalogue.csv", dtype=str, keep_default_na=False)
    icfg = cfg.get("index", {})
    embedder = embedder or Embedder.from_spec(spec_from_config(cfg))
    t0 = time.time()
    emb = embedder.encode_paths(catalogue["image_path"].tolist(), root=data_root)
    log.info("Embedded %d images in %.1fs", len(emb), time.time() - t0)
    manifest = {
        "model_version": embedder.version,
        "experiment": cfg.get("name"),
        "data_root": str(data_root),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    index = CatalogueIndex.build(emb, catalogue[META_COLUMNS], manifest, kind=icfg.get("kind", "flat"))
    out_dir = Path(icfg.get("out_dir", f"artifacts/{cfg.get('name', 'index')}/index"))
    index.save(out_dir)
    index.manifest["version"] = f"{embedder.version}+idx-{file_version(out_dir / 'embeddings.npy')}"
    (out_dir / "manifest.json").write_text(json.dumps(index.manifest, indent=2))
    log.info("Saved index to %s (version %s)", out_dir, index.version)
    return index


def main(argv: list[str] | None = None) -> None:
    from src.config import apply_overrides, load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_index_from_config(apply_overrides(load_config(args.config), args.set))


if __name__ == "__main__":
    main()
