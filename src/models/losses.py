"""Metric-learning losses on L2-normalised embeddings (section 5.3).

All losses take ``embeddings`` (B, D), already L2-normalised, and integer
``labels`` (B,) where equal labels mean "same product". Batches are built P x K
(see ``PKSampler``) so every anchor has positives.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masks(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    return same & ~eye, ~same  # positive mask, negative mask


class TripletLoss(nn.Module):
    """Triplet loss on cosine distance with in-batch mining.

    mining:
      - ``batch_all``: average over all valid triplets with positive loss (no hard mining; E2)
      - ``batch_hard``: hardest positive and hardest negative per anchor
      - ``semi_hard``: per anchor-positive pair, the hardest negative that is still
        farther than the positive (falls back to the easiest negative)
      - ``mixed``: semi-hard plus a down-weighted batch-hard term (``hard_weight``).
        Pure hardest-negative mining tends to collapse every embedding to one
        point (loss stuck at ``margin``); the semi-hard term keeps training stable
        while the hard term still pushes apart look-alike products (E4)
    """

    def __init__(self, margin: float = 0.2, mining: str = "mixed", hard_weight: float = 0.25):
        super().__init__()
        if mining not in {"batch_all", "batch_hard", "semi_hard", "mixed"}:
            raise ValueError(f"Unknown mining {mining!r}")
        self.margin = margin
        self.mining = mining
        self.hard_weight = hard_weight

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = 1.0 - embeddings @ embeddings.T  # cosine distance in [0, 2]
        pos_mask, neg_mask = _masks(labels)
        if self.mining == "batch_all":
            return self._batch_all(dist, pos_mask, neg_mask)
        if self.mining == "batch_hard":
            return self._batch_hard(dist, pos_mask, neg_mask)
        if self.mining == "semi_hard":
            return self._semi_hard(dist, pos_mask, neg_mask)
        semi = self._semi_hard(dist, pos_mask, neg_mask)
        hard = self._batch_hard(dist, pos_mask, neg_mask)
        return (semi + self.hard_weight * hard) / (1 + self.hard_weight)

    def _batch_all(self, dist, pos_mask, neg_mask):
        loss = dist[:, :, None] - dist[:, None, :] + self.margin  # (a, p, n)
        valid = pos_mask[:, :, None] & neg_mask[:, None, :]
        loss = F.relu(loss) * valid
        n_active = (loss > 1e-12).sum().clamp(min=1)
        return loss.sum() / n_active

    def _batch_hard(self, dist, pos_mask, neg_mask):
        hardest_pos = (dist * pos_mask).max(dim=1).values
        hardest_neg = dist.masked_fill(~neg_mask, float("inf")).min(dim=1).values
        has_both = pos_mask.any(1) & neg_mask.any(1)
        loss = F.relu(hardest_pos - hardest_neg + self.margin)[has_both]
        return loss.mean() if len(loss) else dist.sum() * 0.0

    def _semi_hard(self, dist, pos_mask, neg_mask):
        d_ap = dist[:, :, None]  # (a, p, 1)
        d_an = dist[:, None, :]  # (a, 1, n)
        neg = neg_mask[:, None, :]
        semi = neg & (d_an > d_ap) & (d_an < d_ap + self.margin)
        # hardest semi-hard negative, else the easiest negative overall
        semi_d = d_an.expand_as(semi).masked_fill(~semi, float("inf")).min(dim=2).values
        easy_d = d_an.expand_as(semi).masked_fill(~neg, float("-inf")).max(dim=2).values
        chosen = torch.where(torch.isinf(semi_d), easy_d, semi_d)
        loss = F.relu(dist - chosen + self.margin)
        valid = pos_mask & torch.isfinite(chosen)
        return loss[valid].mean() if valid.any() else dist.sum() * 0.0


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020) for single-view batches."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = embeddings @ embeddings.T / self.temperature
        pos_mask, _ = _masks(labels)
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        logits = logits.masked_fill(eye, float("-inf"))
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        n_pos = pos_mask.sum(1)
        has_pos = n_pos > 0
        mean_log_prob_pos = (log_prob.masked_fill(~pos_mask, 0.0)).sum(1)[has_pos] / n_pos[has_pos]
        return -mean_log_prob_pos.mean()


def build_loss(cfg: dict) -> nn.Module:
    name = cfg.get("name", "triplet")
    if name == "triplet":
        return TripletLoss(margin=cfg.get("margin", 0.2), mining=cfg.get("mining", "mixed"),
                           hard_weight=cfg.get("hard_weight", 0.25))
    if name == "supcon":
        return SupConLoss(temperature=cfg.get("temperature", 0.07))
    raise ValueError(f"Unknown loss {name!r}")
