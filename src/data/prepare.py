"""Offline step 1: build the catalogue, product-level splits and query set.

    python -m src.data.prepare --config configs/data_synthetic.yaml
    python -m src.data.prepare --config configs/data_abo.yaml --download
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import apply_overrides, load_config, seed_everything
from src.data.abo import build_abo_catalogue, download_abo
from src.data.augment import AugmentConfig
from src.data.queries import build_query_set
from src.data.splits import check_no_leakage, split_by_product
from src.data.synthetic import make_synthetic_catalogue

log = logging.getLogger(__name__)


def data_report(catalogue: pd.DataFrame, queries: pd.DataFrame) -> str:
    """Markdown sanity report: sizes, split balance, attribute coverage."""
    products = catalogue.drop_duplicates("product_id")
    lines = ["# Data sanity report", ""]
    lines.append(f"- Products: {len(products)}")
    lines.append(f"- Catalogue images: {len(catalogue)}")
    lines.append(f"- Images per product: mean {catalogue.groupby('product_id').size().mean():.2f}")
    lines.append(f"- Categories: {products['category'].nunique()}")
    lines.append(f"- Queries: {len(queries)} ({queries['source'].value_counts().to_dict()})")
    lines.append("")
    lines.append("## Products per split")
    lines.append("")
    lines.append("| split | products | share |")
    lines.append("|---|---|---|")
    for split, n in products["split"].value_counts().items():
        lines.append(f"| {split} | {n} | {n / len(products):.1%} |")
    lines.append("")
    lines.append("## Products per category")
    lines.append("")
    table = pd.crosstab(products["category"], products["split"])
    lines.append("| category | " + " | ".join(table.columns) + " |")
    lines.append("|---|" + "---|" * len(table.columns))
    for cat, row in table.iterrows():
        lines.append(f"| {cat} | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    lines.append("## Attribute coverage (share of products with a normalised value)")
    lines.append("")
    for col in ["color", "material", "style"]:
        lines.append(f"- {col}: {products[col].notna().mean():.1%}")
    return "\n".join(lines) + "\n"


def prepare(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    dcfg = cfg["data"]
    seed = cfg.get("seed", 0)
    seed_everything(seed)
    root = Path(dcfg["root"])
    root.mkdir(parents=True, exist_ok=True)

    if dcfg["source"] == "synthetic":
        syn = dcfg.get("synthetic", {})
        catalogue = make_synthetic_catalogue(
            root,
            n_products=syn.get("n_products", 240),
            views_per_product=syn.get("views_per_product", 4),
            image_size=syn.get("image_size", 224),
            seed=seed,
        )
    elif dcfg["source"] == "abo":
        abo = dcfg.get("abo", {})
        if dcfg.get("download"):
            download_abo(root / "raw")
        catalogue = build_abo_catalogue(
            root / "raw",
            max_products=abo.get("max_products", 10_000),
            min_products_per_category=abo.get("min_products_per_category", 50),
            max_images_per_product=abo.get("max_images_per_product", 8),
            min_images_per_product=abo.get("min_images_per_product", 2),
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown data source {dcfg['source']!r}")

    catalogue = split_by_product(catalogue, dcfg.get("splits"), seed=seed)
    check_no_leakage(catalogue)

    qcfg = dcfg.get("queries", {})
    queries = build_query_set(
        catalogue,
        root,
        splits=tuple(qcfg.get("splits", ["val", "test"])),
        queries_per_product=qcfg.get("per_product", 1),
        lifestyle_csv=qcfg.get("lifestyle_csv"),
        augment=AugmentConfig(**qcfg.get("augment", {})),
        seed=seed + 1,
    )

    processed = root / "processed"
    processed.mkdir(exist_ok=True)
    catalogue.to_csv(processed / "catalogue.csv", index=False)
    queries.to_csv(processed / "queries.csv", index=False)
    (processed / "data_report.md").write_text(data_report(catalogue, queries))
    log.info("Wrote %s (%d images, %d queries)", processed, len(catalogue), len(queries))
    return catalogue, queries


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--download", action="store_true", help="download ABO archives first")
    p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. data.root=data/x")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = apply_overrides(load_config(args.config), args.set)
    if args.download:
        cfg["data"]["download"] = True
    prepare(cfg)


if __name__ == "__main__":
    main()
