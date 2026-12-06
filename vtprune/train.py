"""Fine-tuning and evaluation (Sec. 4.2)."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .logs import format_duration, logger
from .metrics import topk_correct


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
    accumulate: int = 1,
    log_every: int = 0,
) -> dict[str, float]:
    """One pass over ``loader``. Trains when an optimizer is given, otherwise evaluates.

    With ``accumulate=k`` the optimizer steps every k batches, so batch size b with
    accumulation k behaves like batch size b*k (e.g. 2 x 4 = the paper's 8 on a small GPU).
    With ``log_every=n`` the running loss and accuracy are logged every n batches.
    Returns loss, top-1 and top-5 accuracy (%), number of clips and seconds taken.
    """
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, top1, top5, n = 0.0, 0, 0, 0
    start = time.time()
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
            if not torch.isfinite(loss):
                logger.warning("%s: non-finite loss %.4g at batch %d", desc, loss.item(), i)
            total_loss += loss.item() * len(y)
            top1 += topk_correct(logits, y, 1)
            top5 += topk_correct(logits, y, 5)
            n += len(y)
            if log_every and (i % log_every == 0) and i < len(loader):
                elapsed = time.time() - start
                logger.info(
                    "%s: batch %d/%d | loss %.4f | top-1 %.2f%% | %.2f clips/s | eta %s",
                    desc, i, len(loader), total_loss / n, 100 * top1 / n, n / elapsed,
                    format_duration(elapsed / i * (len(loader) - i)),
                )
    seconds = time.time() - start
    return {
        "loss": total_loss / n,
        "top1": 100 * top1 / n,
        "top5": 100 * top5 / n,
        "clips": n,
        "seconds": seconds,
    }


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device | str, desc: str = "eval", log_every: int = 0
) -> dict[str, float]:
    return run_epoch(model, loader, device, optimizer=None, desc=desc, log_every=log_every)
