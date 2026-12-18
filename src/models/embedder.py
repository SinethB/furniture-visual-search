"""Inference wrapper: PIL images -> L2-normalised float32 numpy embeddings."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.backbone import BACKBONES, EmbeddingModel, ModelConfig, load_checkpoint


def preprocess(img: Image.Image, size: int, mean, std) -> torch.Tensor:
    """Resize the short side to ``size``, centre-crop, normalise. Returns (3, size, size)."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class Embedder:
    def __init__(self, model: EmbeddingModel, version: str, device: str | None = None, batch_size: int = 32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.version = version
        self.batch_size = batch_size
        info = BACKBONES[model.cfg.backbone]
        self.mean, self.std = info["mean"], info["std"]
        self.image_size = model.cfg.image_size

    @property
    def dim(self) -> int:
        return self.model.out_dim

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None) -> "Embedder":
        model, ckpt = load_checkpoint(path)
        return cls(model, ckpt.get("version", Path(path).stem), device)

    @classmethod
    def zero_shot(cls, backbone: str, pretrained: bool = True, device: str | None = None, **kwargs) -> "Embedder":
        cfg = ModelConfig(backbone=backbone, pretrained=pretrained, embed_dim=None, finetune="frozen", **kwargs)
        return cls(EmbeddingModel(cfg), version=f"{backbone}-zeroshot", device=device)

    @classmethod
    def from_spec(cls, spec: dict, device: str | None = None) -> "Embedder":
        """``{"checkpoint": path}`` or ``{"backbone": name, "pretrained": bool, ...}``."""
        if spec.get("checkpoint"):
            return cls.from_checkpoint(spec["checkpoint"], device)
        extra = {k: v for k, v in spec.items() if k in ("tiny_config", "image_size")}
        return cls.zero_shot(spec["backbone"], spec.get("pretrained", True), device, **extra)

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        return preprocess(img, self.image_size, self.mean, self.std)

    @torch.inference_mode()
    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[i : i + self.batch_size]]).to(self.device)
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                emb = self.model(batch)
            out.append(emb.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = np.concatenate(out).astype(np.float32)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)

    def encode_paths(self, paths: Sequence[str | Path], root: str | Path = ".") -> np.ndarray:
        chunks = []
        step = self.batch_size * 4
        for i in range(0, len(paths), step):
            imgs = [Image.open(Path(root) / p).convert("RGB") for p in paths[i : i + step]]
            chunks.append(self.encode(imgs))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)


def spec_from_config(cfg: dict) -> dict:
    """Embedder spec from an experiment config; ``checkpoint: auto`` -> ``<train.out_dir>/model.pt``."""
    spec = dict(cfg["embedder"])
    if spec.get("checkpoint") == "auto":
        train_dir = Path(cfg.get("train", {}).get("out_dir", f"artifacts/{cfg['name']}"))
        spec["checkpoint"] = str(train_dir / "model.pt")
    return spec


def file_version(path: str | Path) -> str:
    """Short content hash, used to version index files."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]
