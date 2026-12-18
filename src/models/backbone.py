"""Backbone + projection head + LoRA (sections 5.1, 5.2, 5.4).

Supported backbones:

| name            | weights                              | feature dim |
|-----------------|--------------------------------------|-------------|
| ``dinov2_vitb14`` | ``facebook/dinov2-base`` (ViT-B/14)  | 768 (CLS)   |
| ``clip_vitb16``   | ``openai/clip-vit-base-patch16``     | 512 (proj.) |
| ``toy_cnn``       | random init, for CPU smoke tests     | 128         |

``pretrained: false`` builds the transformer architectures from config with random
weights, so the wiring (LoRA, checkpoints, serving) can be tested offline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)

BACKBONES = {
    "dinov2_vitb14": {"hf_id": "facebook/dinov2-base", "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                      "lora_targets": ["query", "value", "q_proj", "v_proj"]},
    "dinov2_vits14": {"hf_id": "facebook/dinov2-small", "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                      "lora_targets": ["query", "value", "q_proj", "v_proj"]},
    "clip_vitb16": {"hf_id": "openai/clip-vit-base-patch16", "mean": CLIP_MEAN, "std": CLIP_STD,
                    "lora_targets": ["q_proj", "v_proj"]},
    "toy_cnn": {"hf_id": None, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "lora_targets": []},
}


@dataclass
class ModelConfig:
    backbone: str = "dinov2_vitb14"
    pretrained: bool = True
    embed_dim: int | None = 256  # None -> no projection head (zero-shot features)
    finetune: str = "lora"  # frozen | lora | last_blocks | full
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    last_blocks: int = 2
    image_size: int = 224
    tiny_config: dict = field(default_factory=dict)  # overrides for random-init architectures

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


class ToyCNN(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        x = self.features(x)
        # Concatenate-free pooling: mean + max keeps both "what" and "where it is strongest".
        return x.mean((2, 3)) + x.amax((2, 3))


class HFVisionBackbone(nn.Module):
    """Wraps a Hugging Face vision model and returns one pooled vector per image."""

    def __init__(self, name: str, pretrained: bool, tiny_config: dict | None = None):
        super().__init__()
        self.name = name
        hf_id = BACKBONES[name]["hf_id"]
        if name.startswith("dinov2"):
            from transformers import Dinov2Config, Dinov2Model

            if pretrained:
                self.model = Dinov2Model.from_pretrained(hf_id)
            else:
                self.model = Dinov2Model(Dinov2Config(**(tiny_config or {})))
            self.out_dim = self.model.config.hidden_size
            self.kind = "dinov2"
        elif name.startswith("clip"):
            from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

            if pretrained:
                self.model = CLIPVisionModelWithProjection.from_pretrained(hf_id)
            else:
                self.model = CLIPVisionModelWithProjection(CLIPVisionConfig(**(tiny_config or {})))
            self.out_dim = self.model.config.projection_dim
            self.kind = "clip"
        else:
            raise ValueError(name)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values)
        if self.kind == "dinov2":
            return out.pooler_output  # layer-normed CLS token
        return out.image_embeds

    def encoder_layers(self) -> list[nn.Module]:
        if self.kind == "dinov2":
            return list(self.model.encoder.layer)
        return list(self.model.vision_model.encoder.layers)


def build_backbone(cfg: ModelConfig) -> nn.Module:
    if cfg.backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {cfg.backbone!r}; choose from {list(BACKBONES)}")
    if cfg.backbone == "toy_cnn":
        return ToyCNN(cfg.tiny_config.get("out_dim", 128))
    return HFVisionBackbone(cfg.backbone, cfg.pretrained, cfg.tiny_config)


class EmbeddingModel(nn.Module):
    """backbone -> (optional) linear projection -> L2 normalisation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = build_backbone(cfg)
        feat_dim = self.backbone.out_dim
        self.head = nn.Linear(feat_dim, cfg.embed_dim) if cfg.embed_dim else nn.Identity()
        self.out_dim = cfg.embed_dim or feat_dim
        self._configure_trainable()

    def _configure_trainable(self) -> None:
        cfg = self.cfg
        mode = cfg.finetune
        if cfg.backbone == "toy_cnn":
            mode = "full" if mode != "frozen" else mode  # nothing pretrained to protect
        for p in self.backbone.parameters():
            p.requires_grad = mode == "full"
        if mode == "lora":
            from peft import LoraConfig, inject_adapter_in_model

            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=BACKBONES[cfg.backbone]["lora_targets"],
                bias="none",
            )
            self.backbone.model = inject_adapter_in_model(lora_cfg, self.backbone.model)
            for n, p in self.backbone.named_parameters():
                p.requires_grad = "lora_" in n
        elif mode == "last_blocks":
            for layer in self.backbone.encoder_layers()[-cfg.last_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True
        elif mode not in {"frozen", "full"}:
            raise ValueError(f"Unknown finetune mode {mode!r}")
        for p in self.head.parameters():
            p.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(pixel_values)), dim=-1)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Only what differs from the public pretrained weights (LoRA + head + unfrozen blocks).

        For random-init backbones everything is saved, otherwise reloading
        would produce a different network.
        """
        if self.cfg.backbone == "toy_cnn" or not self.cfg.pretrained:
            return {k: v.detach().cpu() for k, v in self.state_dict().items()}
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trainable}

    def num_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total


def save_checkpoint(model: EmbeddingModel, path, version: str, extra: dict | None = None) -> None:
    torch.save(
        {"model_config": model.cfg.to_dict(), "state_dict": model.trainable_state_dict(),
         "version": version, "extra": extra or {}},
        path,
    )


def load_checkpoint(path, map_location="cpu") -> tuple[EmbeddingModel, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = EmbeddingModel(cfg)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
    model.eval()
    return model, ckpt
