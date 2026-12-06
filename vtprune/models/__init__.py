from __future__ import annotations

from pathlib import Path

import torch

from .base import VideoTransformer
from .mvit import MViT
from .timesformer import TimeSformer
from .videoswin import VideoSwin

MODELS = {"timesformer": TimeSformer, "videoswin": VideoSwin, "mvit": MViT}


def build_model(name: str, num_classes: int, num_frames: int = 16, pretrained: bool = True) -> VideoTransformer:
    """Build a model initialised from Kinetics-400 weights, with a new classifier."""
    name = name.lower()
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, choose from {sorted(MODELS)}")
    if name == "timesformer":
        return TimeSformer.build(num_classes, num_frames=num_frames, pretrained=pretrained)
    return MODELS[name].build(num_classes, pretrained=pretrained)


def save_checkpoint(path: str | Path, model: VideoTransformer, classes: dict[int, str], **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write then rename, so an interrupted save keeps the old file
    torch.save({"model": model.name, "classes": classes, "state_dict": model.state_dict(), **meta}, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[VideoTransformer, dict]:
    """Load a checkpoint written by ``scripts/train.py``. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(
        ckpt["model"],
        num_classes=len(ckpt["classes"]),
        num_frames=ckpt.get("num_frames", 16),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


__all__ = ["MODELS", "VideoTransformer", "TimeSformer", "VideoSwin", "MViT", "build_model", "save_checkpoint", "load_checkpoint"]
