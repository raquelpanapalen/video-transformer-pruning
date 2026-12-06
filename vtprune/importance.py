"""Head importance and importance-guided layer pruning (Sec. 3.2-3.3, Fig. 1)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .logs import format_duration, logger
from .metrics import delta_prob, jsd, relevance
from .models import VideoTransformer


@dataclass
class Scores:
    """Mean JSD, dProb and relevance R per unit (a head or a layer), plus the unit names."""

    units: list[str]
    jsd: torch.Tensor
    delta_prob: torch.Tensor
    num_samples: int
    meta: dict = field(default_factory=dict)

    @property
    def relevance(self) -> torch.Tensor:
        return relevance(self.jsd, self.delta_prob)

    def to_dict(self) -> dict:
        return {
            "units": self.units,
            "jsd": self.jsd.tolist(),
            "delta_prob": self.delta_prob.tolist(),
            "relevance": self.relevance.tolist(),
            "num_samples": self.num_samples,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scores":
        return cls(d["units"], torch.tensor(d["jsd"]), torch.tensor(d["delta_prob"]), d["num_samples"], d.get("meta", {}))


def _ablation_scores(model, loader, device, ablations, desc, max_batches=None) -> Scores:
    """Average JSD and dProb between the full model and each ablated version."""
    names = [name for name, _ in ablations]
    jsd_sum = torch.zeros(len(ablations), dtype=torch.float64)
    dp_sum = torch.zeros(len(ablations), dtype=torch.float64)
    n = 0
    total = len(loader) if max_batches is None else min(max_batches, len(loader))
    logger.info(
        "%s: %d ablations x %d batches (%d forward passes per batch)",
        desc, len(ablations), total, len(ablations) + 1,
    )
    log_every = max(1, total // 20)
    start = time.time()
    model.eval()
    with torch.inference_mode():
        for b, (x, y) in enumerate(tqdm(loader, desc=desc, total=total)):
            if b >= total:
                break
            x, y = x.to(device), y.to(device)
            p = model(x).softmax(-1)
            for i, (_, ablate) in enumerate(ablations):
                with ablate():
                    q = model(x).softmax(-1)
                jsd_sum[i] += jsd(p, q).sum().item()
                dp_sum[i] += delta_prob(p, q, y).sum().item()
            n += len(y)
            if (b + 1) % log_every == 0 and b + 1 < total:
                elapsed = time.time() - start
                logger.info(
                    "%s: batch %d/%d, %d clips | %.1f s/batch | eta %s",
                    desc, b + 1, total, n, elapsed / (b + 1),
                    format_duration(elapsed / (b + 1) * (total - b - 1)),
                )
    if n == 0:
        raise ValueError("The loader produced no samples")
    scores = Scores(names, (jsd_sum / n).float(), (dp_sum / n).float(), n)
    order = scores.relevance.argsort().tolist()
    show = lambda idx: ", ".join(f"{names[i]} ({scores.relevance[i]:.4f})" for i in idx)  # noqa: E731
    logger.info("%s: done, %d clips in %s", desc, n, format_duration(time.time() - start))
    logger.info("%s: least relevant: %s", desc, show(order[:5]))
    logger.info("%s: most relevant:  %s", desc, show(order[::-1][:5]))
    return scores


def head_importance(
    model: VideoTransformer,
    loader: DataLoader,
    device: torch.device | str = "cpu",
    kind: str | None = None,
    max_batches: int | None = None,
) -> Scores:
    """One-head ablations: remove each head on its own and measure the model-level impact.

    For TimeSformer pass ``kind='temporal'`` or ``kind='spatial'``.
    """
    if kind is None and len(model.head_kinds()) > 1:
        raise ValueError(f"{model.name} needs kind in {model.head_kinds()}")
    ablations = [
        (f"L{layer}H{head}", lambda layer=layer, head=head: model.mask_heads({layer: [head]}, kind=kind))
        for layer in range(model.num_layers())
        for head in range(model.num_heads(layer))
    ]
    scores = _ablation_scores(model, loader, device, ablations, f"head importance ({model.name})", max_batches)
    scores.meta = {"model": model.name, "kind": kind}
    return scores


def layer_relevance(
    model: VideoTransformer,
    loader: DataLoader,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
) -> Scores:
    """Remove each layer on its own (keeping the other weights) and score it (Fig. 1)."""
    removable = [i for i in range(model.num_layers()) if i not in model.protected_layers()]
    ablations = [(f"L{i}", lambda i=i: model.skip_layers([i])) for i in removable]
    scores = _ablation_scores(model, loader, device, ablations, f"layer relevance ({model.name})", max_batches)
    scores.meta = {"model": model.name, "layers": removable, "protected": sorted(model.protected_layers())}
    return scores


def select_layers(scores: Scores, k: int, mode: str = "low") -> list[int]:
    """Pick the ``k`` layers with the lowest (``mode='low'``) or highest relevance."""
    if mode not in ("low", "high"):
        raise ValueError("mode must be 'low' or 'high'")
    layers = scores.meta["layers"]
    if k > len(layers):
        raise ValueError(f"Only {len(layers)} layers can be pruned")
    order = torch.argsort(scores.relevance, descending=(mode == "high"), stable=True)
    return sorted(layers[i] for i in order[:k].tolist())
