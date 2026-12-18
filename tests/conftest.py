import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    """A tiny synthetic dataset prepared once per test session."""
    from src.config import load_config
    from src.data.prepare import prepare

    root = tmp_path_factory.mktemp("data")
    cfg = load_config(ROOT / "configs" / "synthetic" / "base.yaml")
    cfg["data"]["root"] = str(root)
    cfg["data"]["synthetic"] = {"n_products": 48, "views_per_product": 3, "image_size": 96}
    cfg["data"]["queries"]["per_product"] = 1
    cfg["model"]["image_size"] = 64
    cfg["train"].update({"p": 8, "k": 3, "epochs": 2, "steps_per_epoch": 3, "num_workers": 0,
                         "out_dir": str(tmp_path_factory.mktemp("artifacts"))})
    cfg["eval"] = {"top_n": 20, "latency_queries": 3}
    cfg["name"] = "tiny"
    prepare(cfg)
    return cfg


@pytest.fixture(scope="session")
def tiny_engine(tiny_cfg):
    import pandas as pd

    from src.index import META_COLUMNS, CatalogueIndex
    from src.models.embedder import Embedder
    from src.search import SearchEngine

    root = Path(tiny_cfg["data"]["root"])
    cat = pd.read_csv(root / "processed" / "catalogue.csv", dtype=str, keep_default_na=False)
    emb = Embedder.zero_shot("toy_cnn", pretrained=False, image_size=64)
    vecs = emb.encode_paths(cat["image_path"].tolist(), root=root)
    index = CatalogueIndex.build(vecs, cat[META_COLUMNS], {"version": "test-index"})
    return SearchEngine(emb, index, top_n=20)
