from __future__ import annotations

from torch.utils.data import DataLoader

from .base import ClipDataset, VideoSample, VideoSource
from .dai import DAI
from .ucf101 import UCF101

DATASETS = {"ucf101": UCF101, "dai": DAI}


def build_source(name: str, root: str, split: str) -> VideoSource:
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}, choose from {sorted(DATASETS)}")
    return DATASETS[name](root, split)


def build_loader(
    cfg: dict,
    split: str,
    shuffle: bool | None = None,
    batch_size: int | None = None,
    augment: bool | None = None,
) -> DataLoader:
    """Build a loader from a config file. By default only the training split is shuffled
    and augmented (random crop); pass ``shuffle`` / ``augment`` to override."""
    data = cfg["data"]
    dataset = ClipDataset(
        build_source(data["dataset"], data["root"], split),
        train=(split == "train") if augment is None else augment,
        num_frames=data.get("num_frames", 16),
        resize=data.get("resize", 256),
        crop=data.get("crop", 224),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg["train"]["batch_size"],
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=data.get("num_workers", 8),
        pin_memory=True,
    )


__all__ = ["ClipDataset", "VideoSample", "VideoSource", "UCF101", "DAI", "build_source", "build_loader"]
