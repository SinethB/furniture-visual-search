import numpy as np
import pytest
import torch
from PIL import Image

from src.models.backbone import EmbeddingModel, ModelConfig, load_checkpoint, save_checkpoint
from src.models.embedder import Embedder

TINY_DINO = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
             "patch_size": 14, "image_size": 56}
TINY_CLIP = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
             "patch_size": 14, "image_size": 56, "projection_dim": 24}


@pytest.mark.parametrize("backbone,tiny", [("dinov2_vitb14", TINY_DINO), ("clip_vitb16", TINY_CLIP)])
def test_lora_only_trains_adapters_and_head(backbone, tiny):
    cfg = ModelConfig(backbone=backbone, pretrained=False, embed_dim=16, finetune="lora", lora_r=2,
                      image_size=56, tiny_config=tiny)
    model = EmbeddingModel(cfg)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n or n.startswith("head.") for n in trainable)
    out = model(torch.randn(2, 3, 56, 56))
    assert out.shape == (2, 16)
    assert torch.allclose(out.norm(dim=1), torch.ones(2), atol=1e-5)


def test_last_blocks_mode():
    cfg = ModelConfig(backbone="dinov2_vitb14", pretrained=False, embed_dim=8, finetune="last_blocks",
                      last_blocks=1, image_size=56, tiny_config=TINY_DINO)
    model = EmbeddingModel(cfg)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("encoder.layer.1." in n for n in trainable)
    assert not any("encoder.layer.0." in n for n in trainable)


def test_checkpoint_roundtrip(tmp_path):
    cfg = ModelConfig(backbone="dinov2_vitb14", pretrained=False, embed_dim=16, finetune="lora", lora_r=2,
                      image_size=56, tiny_config=TINY_DINO)
    model = EmbeddingModel(cfg).eval()
    save_checkpoint(model, tmp_path / "m.pt", version="v-test")
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(2, 3, 56, 56)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-5)
    assert ckpt["version"] == "v-test"
    emb = Embedder.from_checkpoint(tmp_path / "m.pt", device="cpu")
    vecs = emb.encode([Image.new("RGB", (80, 60), "red"), Image.new("RGB", (60, 90), "blue")])
    assert vecs.shape == (2, 16) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5)
