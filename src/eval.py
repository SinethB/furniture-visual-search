"""Offline step 4: evaluation, re-ranking weight tuning, ablation report (section 8).

    # one experiment: (tune re-rank weights on val), evaluate on test, write results.json
    python -m src.eval --config configs/e5_rerank.yaml
    # ablation table from several experiments
    python -m src.eval --report artifacts/*/results.json --out reports/ablation.md

Protocol: queries come from held-out (val/test) products. The searchable gallery
is the whole catalogue (train products act as distractors), minus the catalogue
image each augmented query was made from.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.index import META_COLUMNS, CatalogueIndex
from src.rerank import RerankWeights, attribute_scores, color_distribution, query_signals, weight_grid

log = logging.getLogger(__name__)
KS = (1, 5, 10)


# ---------------------------------------------------------------- metrics
def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """``ranks``: 1-based rank of the correct product per query (inf if missing)."""
    return float(np.mean(ranks <= k))


def average_precision_at_k(relevant: np.ndarray, k: int, n_relevant: int) -> float:
    """AP@k for one ranked list of booleans."""
    rel = relevant[:k].astype(float)
    if n_relevant == 0:
        return 0.0
    precision = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float((precision * rel).sum() / min(n_relevant, k))


def percentile_ms(samples: list[float], q: float) -> float:
    return round(float(np.percentile(samples, q)), 1) if samples else float("nan")


# ---------------------------------------------------------------- candidate cache
class QueryCandidates:
    """Top-N products per query with visual + attribute scores, so re-rank weights
    can be swept without re-searching."""

    def __init__(self, gt: list[str], gt_category: list[str], cand_ids: list[list[str]],
                 cand_category: list[list[str]], features: list[np.ndarray], image_ap: list[float]):
        self.gt, self.gt_category = gt, gt_category
        self.cand_ids, self.cand_category = cand_ids, cand_category
        self.features = features  # per query: (n_cand, 4) = visual, color, material, category
        self.image_ap = image_ap

    def metrics(self, weights: RerankWeights, ks=KS, cat_k: int = 10) -> dict:
        w = np.array([weights.visual, weights.color, weights.material, weights.category], dtype=np.float32)
        ranks, cat_prec, rr = [], [], []
        for gt, gcat, ids, cats, feats in zip(self.gt, self.gt_category, self.cand_ids, self.cand_category,
                                              self.features):
            order = np.argsort(-(feats @ w), kind="stable") if len(ids) else np.array([], int)
            ranked = [ids[i] for i in order]
            rank = ranked.index(gt) + 1 if gt in ranked else np.inf
            ranks.append(rank)
            rr.append(1.0 / rank if rank <= 10 else 0.0)
            top_cats = [cats[i] for i in order[:cat_k]]
            cat_prec.append(np.mean([c == gcat for c in top_cats]) if top_cats else 0.0)
        ranks = np.array(ranks, dtype=float)
        out = {f"recall@{k}": round(recall_at_k(ranks, k), 4) for k in ks}
        out["mAP@10"] = round(float(np.mean(self.image_ap)), 4)  # image-level, visual ranking
        out["MRR@10"] = round(float(np.mean(rr)), 4)
        out[f"category_precision@{cat_k}"] = round(float(np.mean(cat_prec)), 4)
        out["n_queries"] = len(ranks)
        return out


def collect_candidates(index: CatalogueIndex, query_emb: np.ndarray, queries: pd.DataFrame, data_root: Path,
                       top_n: int = 50) -> QueryCandidates:
    scores, ids = index.search_images(query_emb, top_n * 4 + 1)
    gt, gcat, cand_ids, cand_cat, feats, aps = [], [], [], [], [], []
    meta = index.meta
    for qi, q in enumerate(queries.itertuples(index=False)):
        exclude = set()
        held = getattr(q, "held_out_image_id", None)
        if held:
            row = index.row_of(held)
            if row is not None:
                exclude.add(row)
        # image-level AP@10 over the visual ranking
        valid = [(s, i) for s, i in zip(scores[qi], ids[qi]) if i >= 0 and i not in exclude]
        rel = np.array([meta.at[int(i), "product_id"] == q.product_id for _, i in valid])
        n_rel = len(set(index.product_rows(q.product_id).tolist()) - exclude)
        aps.append(average_precision_at_k(rel, 10, n_rel))

        cands = index.group_by_product(scores[qi], ids[qi], exclude)[:top_n]
        img = Image.open(data_root / q.image_path).convert("RGB")
        sig = query_signals(None, query_emb[qi], index.centroids, color_dist=color_distribution(img))
        f = np.zeros((len(cands), 4), dtype=np.float32)
        for j, c in enumerate(cands):
            m = meta.iloc[c.row]
            f[j] = (c.visual, *attribute_scores(sig, m["color"], m["material"], m["category"]))
        gt.append(q.product_id)
        gcat.append(q.category)
        cand_ids.append([c.product_id for c in cands])
        cand_cat.append([meta.at[c.row, "category"] for c in cands])
        feats.append(f)
    return QueryCandidates(gt, gcat, cand_ids, cand_cat, feats, aps)


# ---------------------------------------------------------------- evaluation
def build_gallery(embedder, catalogue: pd.DataFrame, data_root: Path, gallery_splits: tuple[str, ...] | None
                  ) -> CatalogueIndex:
    gallery = catalogue if not gallery_splits else catalogue[catalogue["split"].isin(gallery_splits)]
    emb = embedder.encode_paths(gallery["image_path"].tolist(), root=data_root)
    return CatalogueIndex.build(emb, gallery[META_COLUMNS], {"model_version": embedder.version})


def measure_latency(engine, queries: pd.DataFrame, data_root: Path, n: int = 50) -> dict:
    samples = []
    for path in queries["image_path"].head(n):
        img = Image.open(data_root / path)
        t0 = time.perf_counter()
        engine.search(img, top_k=10)
        samples.append((time.perf_counter() - t0) * 1000)
    return {"latency_p50_ms": percentile_ms(samples, 50), "latency_p95_ms": percentile_ms(samples, 95),
            "latency_device": engine.embedder.device}


def evaluate_embedder(embedder, catalogue: pd.DataFrame, queries: pd.DataFrame, data_root: str | Path,
                      split: str = "test", gallery_splits: tuple[str, ...] | None = None,
                      weights: RerankWeights | None = None, top_n: int = 50, latency_queries: int = 50,
                      index: CatalogueIndex | None = None, return_candidates: bool = False):
    data_root = Path(data_root)
    q = queries[queries["split"] == split].reset_index(drop=True)
    if q.empty:
        raise ValueError(f"No queries for split {split!r}; is the dataset large enough?")
    index = index or build_gallery(embedder, catalogue, data_root, gallery_splits)
    q_emb = embedder.encode_paths(q["image_path"].tolist(), root=data_root)
    cands = collect_candidates(index, q_emb, q, data_root, top_n)
    metrics = cands.metrics(weights or RerankWeights())
    if latency_queries:
        from src.search import SearchEngine

        metrics.update(measure_latency(SearchEngine(embedder, index, weights, top_n), q, data_root,
                                       latency_queries))
    return (metrics, cands, index) if return_candidates else metrics


def tune_weights(cands: QueryCandidates, grid: list[RerankWeights] | None = None) -> tuple[RerankWeights, dict]:
    """Pick weights maximising recall@1 (then recall@5) on validation candidates."""
    base = cands.metrics(RerankWeights())
    best_w, best_m = RerankWeights(), base
    key = lambda m: (m["recall@1"], m["recall@5"], m["category_precision@10"])  # noqa: E731
    for w in grid or weight_grid():
        m = cands.metrics(w)
        if key(m) > key(best_m):
            best_w, best_m = w, m
    log.info("Re-rank tuning: visual-only R@1 %.4f -> best %.4f with %s", base["recall@1"], best_m["recall@1"],
             best_w.to_dict())
    return best_w, {"val_visual_only": base, "val_best": best_m}


# ---------------------------------------------------------------- error analysis
def error_analysis(cands: QueryCandidates, queries: pd.DataFrame, weights: RerankWeights, index: CatalogueIndex,
                   data_root: Path, out_dir: Path, max_examples: int = 12) -> dict:
    """Bucket top-1 failures and save a contact sheet (query | top-3)."""
    w = np.array([weights.visual, weights.color, weights.material, weights.category], dtype=np.float32)
    buckets: dict[str, int] = {}
    examples = []
    prod = index.products
    for i, (gt, ids, feats) in enumerate(zip(cands.gt, cands.cand_ids, cands.features)):
        if not ids:
            continue
        order = np.argsort(-(feats @ w), kind="stable")
        top = ids[order[0]]
        if top == gt:
            continue
        g, t = prod.loc[gt], prod.loc[top]
        if g["category"] != t["category"]:
            bucket = "wrong_category"
        elif g["color"] != t["color"]:
            bucket = "same_category_wrong_color"
        elif g.get("style", "") != t.get("style", ""):
            bucket = "same_category_wrong_style"
        else:
            bucket = "same_category_near_duplicate"
        buckets[bucket] = buckets.get(bucket, 0) + 1
        if len(examples) < max_examples:
            examples.append((queries.iloc[i]["image_path"], gt, [ids[j] for j in order[:3]], bucket))

    if examples:
        cell = 128
        sheet = Image.new("RGB", (cell * 5, cell * len(examples)), "white")
        for r, (qpath, gt, top3, _) in enumerate(examples):
            tiles = [data_root / qpath, data_root / prod.loc[gt, "image_path"]]
            tiles += [data_root / prod.loc[p, "image_path"] for p in top3]
            for c, path in enumerate(tiles):
                sheet.paste(Image.open(path).convert("RGB").resize((cell, cell)), (c * cell, r * cell))
        sheet.save(out_dir / "failures.jpg", quality=85)
    total = len(cands.gt)
    return {"n_failures@1": int(sum(buckets.values())), "n_queries": total, "buckets": buckets,
            "contact_sheet": "failures.jpg (columns: query | ground truth | top-1 | top-2 | top-3)"}


# ---------------------------------------------------------------- experiment runner
def run_experiment(cfg: dict) -> dict:
    from src.config import seed_everything
    from src.models.embedder import Embedder, spec_from_config

    seed_everything(cfg.get("seed", 0))
    data_root = Path(cfg["data"]["root"])
    out_dir = Path(cfg.get("eval", {}).get("out_dir", f"artifacts/{cfg['name']}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    catalogue = pd.read_csv(data_root / "processed" / "catalogue.csv", dtype=str, keep_default_na=False)
    queries = pd.read_csv(data_root / "processed" / "queries.csv", dtype=str, keep_default_na=False)
    ecfg = cfg.get("eval", {})
    top_n = ecfg.get("top_n", 50)

    embedder = Embedder.from_spec(spec_from_config(cfg))
    index = build_gallery(embedder, catalogue, data_root, None)

    rcfg = cfg.get("rerank", {})
    weights = RerankWeights(**rcfg.get("weights", {}))
    tuning = None
    if rcfg.get("tune"):
        _, val_cands, _ = evaluate_embedder(embedder, catalogue, queries, data_root, "val", index=index,
                                            top_n=top_n, latency_queries=0, return_candidates=True)
        weights, tuning = tune_weights(val_cands)
        (out_dir / "rerank_weights.json").write_text(json.dumps(weights.to_dict(), indent=2))

    metrics, test_cands, _ = evaluate_embedder(embedder, catalogue, queries, data_root, "test", index=index,
                                               weights=weights, top_n=top_n,
                                               latency_queries=ecfg.get("latency_queries", 50),
                                               return_candidates=True)
    test_q = queries[queries["split"] == "test"].reset_index(drop=True)
    errors = error_analysis(test_cands, test_q, weights, index, data_root, out_dir)
    result = {
        "id": cfg.get("id", cfg["name"]),
        "name": cfg["name"],
        "description": cfg.get("description", ""),
        "model_version": embedder.version,
        "seed": cfg.get("seed", 0),
        "rerank_weights": weights.to_dict(),
        "test": metrics,
        "tuning": tuning,
        "errors": errors,
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    log.info("%s test: %s", cfg["name"], {k: v for k, v in metrics.items() if k.startswith(("recall", "mAP"))})
    return result


def ablation_table(results: list[dict]) -> str:
    cols = ["recall@1", "recall@5", "recall@10", "mAP@10", "category_precision@10", "latency_p50_ms",
            "latency_p95_ms"]
    lines = ["# Ablation (held-out test split)", "",
             "| ID | Configuration | " + " | ".join(cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for r in sorted(results, key=lambda r: r["id"]):
        t = r["test"]
        cells = [f"{t[c]:.3f}" if isinstance(t.get(c), float) and "latency" not in c else str(t.get(c, "–"))
                 for c in cols]
        lines.append(f"| {r['id']} | {r['description'] or r['name']} | " + " | ".join(cells) + " |")
    lines += ["", f"Queries per experiment: {results[0]['test']['n_queries'] if results else 0}. "
              "Latency: single query end-to-end (embed + search + re-rank) on "
              f"{results[0]['test'].get('latency_device', '?') if results else '?'}.", ""]
    for r in sorted(results, key=lambda r: r["id"]):
        if r.get("errors", {}).get("buckets"):
            lines.append(f"- {r['id']} top-1 failure buckets: {r['errors']['buckets']}")
        if r.get("tuning"):
            lines.append(f"- {r['id']} tuned re-rank weights: {r['rerank_weights']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from src.config import apply_overrides, load_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="experiment config to evaluate")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--report", nargs="*", help="results.json files (globs ok) for the ablation table")
    p.add_argument("--out", default="reports/ablation.md")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.config:
        run_experiment(apply_overrides(load_config(args.config), args.set))
    if args.report:
        files = sorted({f for pattern in args.report for f in glob.glob(pattern)})
        results = [json.loads(Path(f).read_text()) for f in files]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(ablation_table(results))
        print(Path(args.out).read_text())


if __name__ == "__main__":
    main()
