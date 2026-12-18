"""Online pipeline (section 4): image -> embedding -> top-N images -> products -> re-rank -> top-k."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from src.index import CatalogueIndex
from src.rerank import QuerySignals, RerankWeights, query_signals, rerank


class SearchEngine:
    def __init__(self, embedder, index: CatalogueIndex, weights: RerankWeights | None = None, top_n: int = 50):
        if embedder.dim != index.manifest.get("dim", embedder.dim):
            raise ValueError(f"Embedder dim {embedder.dim} != index dim {index.manifest['dim']}")
        self.embedder = embedder
        self.index = index
        self.weights = weights or RerankWeights()
        self.top_n = top_n

    @classmethod
    def from_paths(cls, index_dir: str | Path, embedder_spec: dict, weights_path: str | Path | None = None,
                   top_n: int = 50, device: str | None = None) -> "SearchEngine":
        from src.models.embedder import Embedder

        weights = RerankWeights()
        if weights_path and Path(weights_path).exists():
            weights = RerankWeights(**json.loads(Path(weights_path).read_text()))
        return cls(Embedder.from_spec(embedder_spec, device), CatalogueIndex.load(index_dir), weights, top_n)

    @property
    def version(self) -> str:
        return self.embedder.version

    def rank(self, emb: np.ndarray, sig: QuerySignals, top_k: int, filters: dict | None = None,
             exclude_rows: set[int] | None = None, weights: RerankWeights | None = None,
             n: int | None = None) -> list[dict]:
        """Rank products for one query embedding (shared by the API and evaluation)."""
        weights = weights or self.weights
        n = n or max(self.top_n, top_k * 3)
        allowed = self.index.allowed_rows(filters)
        scores, ids = self.index.search_images(emb[None], n + len(exclude_rows or ()), allowed)
        cands = self.index.group_by_product(scores[0], ids[0], exclude_rows)
        rows = []
        meta = self.index.meta
        for c in cands:
            m = meta.iloc[c.row]
            rows.append({"product_id": c.product_id, "visual": c.visual, "row": c.row,
                         "category": m["category"], "color": m["color"], "material": m["material"],
                         "name": m.get("name", ""), "image_path": m["image_path"]})
        if not weights.is_visual_only:
            rows = rerank(rows, sig, weights)
        else:
            for r in rows:
                r["score"] = r["visual"]
        return rows[:top_k]

    def search(self, image: Image.Image, top_k: int = 10, category: str | None = None,
               color: str | None = None, material: str | None = None) -> dict:
        t0 = time.perf_counter()
        image = image.convert("RGB")
        emb = self.embedder.encode([image])[0]
        sig = query_signals(image, emb, self.index.centroids, category, material)
        results = self.rank(emb, sig, top_k, {"category": category, "color": color, "material": material})
        latency_ms = (time.perf_counter() - t0) * 1000
        return {
            "query_id": uuid.uuid4().hex[:12],
            "latency_ms": round(latency_ms, 1),
            "model_version": self.version,
            "results": [
                {
                    "product_id": r["product_id"],
                    "score": round(float(r["score"]), 4),
                    "visual_similarity": round(float(r["visual"]), 4),
                    "category": r["category"],
                    "color": r["color"],
                    "material": r["material"],
                    "name": r["name"],
                    "image_url": f"/static/catalogue/{r['image_path']}",
                }
                for r in results
            ],
        }
