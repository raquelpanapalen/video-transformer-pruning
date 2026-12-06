from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset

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


def random_subset(loader: DataLoader, max_batches: int | None, seed: int = 0) -> DataLoader:
    """A loader over a fixed random subset of ``max_batches`` batches.

    Split lists are sorted by class, so the first batches would cover only a few classes.
    Returns ``loader`` unchanged when it is already small enough.
    """
    if not max_batches or max_batches >= len(loader):
        return loader
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(loader.dataset), generator=g)[: max_batches * loader.batch_size].tolist()
    subset = Subset(loader.dataset, idx)
    subset.classes = loader.dataset.classes
    return DataLoader(subset, batch_size=loader.batch_size, num_workers=loader.num_workers)


__all__ = ["random_subset", "ClipDataset", "VideoSample", "VideoSource", "UCF101", "DAI", "build_source", "build_loader"]
