"""Parameter and FLOP counting for the pruning tables."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_gflops(model: nn.Module, num_frames: int = 16, size: int = 224) -> float:
    """GFLOPs of one forward pass on one clip, counting a multiply-add as one FLOP.

    This is the convention used by fvcore and the torchvision model cards
    (e.g. 82.84 GFLOPs for Video Swin-S), which is what the paper reports.
    """
    device = next(model.parameters()).device
    x = torch.zeros(1, num_frames, 3, size, size, device=device)
    was_training = model.training
    model.eval()
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(x)
    model.train(was_training)
    return counter.get_total_flops() / 2 / 1e9
