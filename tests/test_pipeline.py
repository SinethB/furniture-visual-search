"""End-to-end: train -> checkpoint -> evaluate (with re-rank tuning) -> ablation report -> index."""

import copy
import json
from pathlib import Path

from src.eval import ablation_table, run_experiment
from src.index import CatalogueIndex, build_index_from_config
from src.train import train


def test_end_to_end(tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["train"]["out_dir"] = str(tmp_path / "run")
    cfg["eval"]["out_dir"] = str(tmp_path / "run")
    cfg["train"]["loss"] = {"name": "triplet", "mining": "mixed", "hard_warmup_epochs": 1}
    out = train(cfg)
    assert Path(out["checkpoint"]).exists()
    history = json.loads((tmp_path / "run" / "history.json").read_text())
    assert history and "val_recall@5" in history[0]

    cfg["id"], cfg["description"] = "E4", "tiny"
    cfg["embedder"] = {"checkpoint": "auto"}
    cfg["rerank"] = {"tune": True}
    result = run_experiment(cfg)
    t = result["test"]
    assert 0 <= t["recall@1"] <= t["recall@5"] <= t["recall@10"] <= 1
    assert t["latency_p50_ms"] > 0
    assert (tmp_path / "run" / "rerank_weights.json").exists()

    table = ablation_table([result])
    assert "| E4 |" in table and "recall@1" in table

    cfg["index"] = {"out_dir": str(tmp_path / "index")}
    build_index_from_config(cfg)
    loaded = CatalogueIndex.load(tmp_path / "index")
    assert loaded.version.startswith("tiny-ep") and "+idx-" in loaded.version
