"""Importance metrics from Sec. 3.2-3.3 of the paper."""

from __future__ import annotations

import torch

_EPS = 1e-12


def jsd(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence per row, base 2, so it lies in [0, 1] (Eq. 4).

    ``p`` and ``q`` are probability distributions of shape ``(B, C)``. Computed on the CPU
    in float64 (Apple MPS has no float64); the result is float32 on the CPU.
    """
    p = p.detach().cpu().double().clamp_min(0)
    q = q.detach().cpu().double().clamp_min(0)
    m = 0.5 * (p + q)

    def kl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.where(a > 0, a * (torch.log2(a + _EPS) - torch.log2(b + _EPS)), 0.0).sum(-1)

    return (0.5 * kl(p, m) + 0.5 * kl(q, m)).clamp(0, 1).float()


def delta_prob(p: torch.Tensor, q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Absolute change of the true-class probability, per row (Eq. 3)."""
    idx = target.view(-1, 1)
    return (p.gather(1, idx) - q.gather(1, idx)).abs().squeeze(1)


def relevance(jsd_value: torch.Tensor, delta_prob_value: torch.Tensor) -> torch.Tensor:
    """Layer relevance score R = (JSD + dProb) / 2 (Eq. 6)."""
    return 0.5 * (jsd_value + delta_prob_value)


def topk_correct(logits: torch.Tensor, target: torch.Tensor, k: int = 1) -> int:
    k = min(k, logits.shape[1])
    top = logits.topk(k, dim=1).indices
    return int((top == target.view(-1, 1)).any(dim=1).sum())
