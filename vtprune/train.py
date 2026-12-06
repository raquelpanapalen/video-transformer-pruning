"""Fine-tuning and evaluation (Sec. 4.2)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import topk_correct


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
    accumulate: int = 1,
) -> dict[str, float]:
    """One pass over ``loader``. Trains when an optimizer is given, otherwise evaluates.

    With ``accumulate=k`` the optimizer steps every k batches, so batch size b with
    accumulation k behaves like batch size b*k (e.g. 2 x 4 = the paper's 8 on a small GPU).
    """
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, top1, top5, n = 0.0, 0, 0, 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train):
        for i, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                (loss / accumulate).backward()
                if i % accumulate == 0 or i == len(loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(y)
            top1 += topk_correct(logits, y, 1)
            top5 += topk_correct(logits, y, 5)
            n += len(y)
    return {"loss": total_loss / n, "top1": 100 * top1 / n, "top5": 100 * top5 / n}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device | str, desc: str = "eval") -> dict[str, float]:
    return run_epoch(model, loader, device, optimizer=None, desc=desc)
