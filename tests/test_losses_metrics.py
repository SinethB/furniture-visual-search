import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.eval import average_precision_at_k, recall_at_k
from src.models.losses import SupConLoss, TripletLoss


def _clustered(n_classes=4, k=4, spread=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = F.normalize(torch.randn(n_classes, 16, generator=g), dim=1)
    x = centers.repeat_interleave(k, 0) + spread * torch.randn(n_classes * k, 16, generator=g)
    return F.normalize(x, dim=1), torch.arange(n_classes).repeat_interleave(k)


@pytest.mark.parametrize("mining", ["batch_all", "batch_hard", "semi_hard", "mixed"])
def test_triplet_separated_vs_collapsed(mining):
    emb, labels = _clustered()
    loss_fn = TripletLoss(margin=0.2, mining=mining)
    assert loss_fn(emb, labels).item() < 0.05
    collapsed = F.normalize(torch.ones(16, 16), dim=1)
    assert loss_fn(collapsed, labels).item() == pytest.approx(0.2, abs=1e-4)


def test_losses_backprop():
    emb, labels = _clustered(spread=0.5)
    emb = emb.clone().requires_grad_(True)
    for loss_fn in [TripletLoss(mining="mixed"), SupConLoss()]:
        loss = loss_fn(F.normalize(emb, dim=1), labels)
        loss.backward()
        assert torch.isfinite(loss) and emb.grad is not None
        emb.grad = None


def test_supcon_prefers_clustered():
    good, labels = _clustered(spread=0.01)
    bad, _ = _clustered(spread=2.0, seed=1)
    assert SupConLoss()(good, labels) < SupConLoss()(bad, labels)


def test_recall_and_ap():
    ranks = np.array([1, 3, 12, np.inf])
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.5
    assert recall_at_k(ranks, 10) == 0.5
    assert average_precision_at_k(np.array([1, 0, 1, 0]), 10, 2) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision_at_k(np.array([0, 0, 0]), 10, 2) == 0.0
