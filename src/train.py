"""Offline step 2: fine-tune the embedding model with metric learning (section 5).

    python -m src.train --config configs/e4_lora_triplet_hard.yaml
    python -m src.train --config configs/smoke.yaml --set train.epochs=1

Saves the best checkpoint (by validation recall@5) to ``<out_dir>/model.pt`` and a
training history to ``<out_dir>/history.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import apply_overrides, load_config, seed_everything
from src.data.augment import AugmentConfig
from src.data.datasets import CatalogueImageDataset, PKSampler
from src.models.backbone import EmbeddingModel, ModelConfig, save_checkpoint
from src.models.embedder import Embedder
from src.models.losses import build_loss

log = logging.getLogger(__name__)


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int, min_ratio: float = 0.01):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def _amp_dtype(name: str | None, device: str):
    if device != "cuda" or not name:
        return None
    if name == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def train(cfg: dict) -> dict:
    seed = cfg.get("seed", 0)
    seed_everything(seed)
    tcfg = cfg["train"]
    data_root = Path(cfg["data"]["root"])
    out_dir = Path(tcfg.get("out_dir", f"artifacts/{cfg['name']}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = tcfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

    catalogue = pd.read_csv(data_root / "processed" / "catalogue.csv", dtype=str, keep_default_na=False)
    queries = pd.read_csv(data_root / "processed" / "queries.csv", dtype=str, keep_default_na=False)
    train_df = catalogue[catalogue["split"] == "train"]

    model_cfg = ModelConfig.from_dict(cfg["model"])
    model = EmbeddingModel(model_cfg).to(device)
    n_train, n_total = model.num_parameters()
    log.info("Model %s (%s): %.2fM / %.2fM trainable params", model_cfg.backbone, model_cfg.finetune,
             n_train / 1e6, n_total / 1e6)
    embedder = Embedder(model, version=cfg["name"], device=device, batch_size=tcfg.get("eval_batch_size", 64))

    dataset = CatalogueImageDataset(
        train_df, data_root, embedder.preprocess,
        p_query_aug=tcfg.get("p_query_aug", 0.5),
        augment=AugmentConfig(**cfg["data"].get("queries", {}).get("augment", {})),
        seed=seed,
    )
    sampler = PKSampler(dataset.labels, tcfg["p"], tcfg["k"], tcfg.get("steps_per_epoch"), seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=tcfg.get("num_workers", 4),
                        pin_memory=device == "cuda", persistent_workers=tcfg.get("num_workers", 4) > 0)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.05))
    epochs = tcfg["epochs"]
    total_steps = epochs * len(sampler)
    scheduler = cosine_with_warmup(optimizer, int(tcfg.get("warmup_frac", 0.05) * total_steps), total_steps)
    amp_dtype = _amp_dtype(tcfg.get("precision"), device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    criterion = build_loss(tcfg["loss"])
    # Curriculum for hard mining: semi-hard only for the first epochs, then add the
    # batch-hard term. Starting with hardest negatives tends to collapse embeddings.
    hard_warmup = tcfg["loss"].get("hard_warmup_epochs", 0)
    full_hard_weight = getattr(criterion, "hard_weight", None)

    from src.eval import evaluate_embedder  # local import: eval imports train-free modules only

    history, best, bad_epochs = [], -1.0, 0
    patience = tcfg.get("patience", 3)
    for epoch in range(epochs):
        model.train()
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        if full_hard_weight is not None:
            criterion.hard_weight = 0.0 if epoch < hard_warmup else full_hard_weight
        t0, running = time.time(), 0.0
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
                emb = model(x)
            loss = criterion(emb.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, tcfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
        train_loss = running / max(1, len(sampler))

        model.eval()
        val = evaluate_embedder(embedder, catalogue, queries, data_root, split="val",
                                gallery_splits=tuple(tcfg.get("val_gallery_splits", ["val"])), latency_queries=0)
        record = {"epoch": epoch + 1, "train_loss": round(train_loss, 4), "lr": scheduler.get_last_lr()[0],
                  "seconds": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in val.items()}}
        history.append(record)
        log.info("epoch %d | loss %.4f | val R@1 %.3f R@5 %.3f | %.0fs", epoch + 1, train_loss,
                 val["recall@1"], val["recall@5"], record["seconds"])

        score = val["recall@5"] + 1e-3 * val["recall@1"]  # tie-break on R@1
        if score > best:
            best, bad_epochs = score, 0
            save_checkpoint(model, out_dir / "model.pt", version=f"{cfg['name']}-ep{epoch + 1}",
                            extra={"val": val, "seed": seed})
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log.info("Early stopping after %d epochs without improvement", patience)
                break
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_score": best, "history": history, "checkpoint": str(out_dir / "model.pt")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=1")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(apply_overrides(load_config(args.config), args.set))


if __name__ == "__main__":
    main()
