"""UCF101 (Soomro et al., 2012) with the official train/test lists.

Expected layout (the official ``UCF101.rar`` and ``UCF101TrainTestSplits-RecognitionTask.zip``)::

    <root>/videos/<ClassName>/v_<ClassName>_gXX_cXX.avi
    <root>/ucfTrainTestlist/{classInd.txt, trainlist01.txt, testlist01.txt, ...}

The validation set is a fixed 10 % of the official training list.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from tqdm import tqdm

from .base import VideoSample, VideoSource, count_frames

VAL_FRACTION = 0.1
VAL_SEED = 102938


class UCF101(VideoSource):
    def __init__(self, root: str | Path, split: str, fold: int = 1) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {split!r}")
        if fold not in (1, 2, 3):
            raise ValueError("UCF101 has folds 1, 2 and 3")
        self.root = Path(root)
        self.split = split
        self.fold = fold
        self.list_dir = self.root / "ucfTrainTestlist"
        self._classes = self._read_classes()
        self._samples = self._read_samples()

    def classes(self) -> dict[int, str]:
        return self._classes

    def samples(self) -> list[VideoSample]:
        return self._samples

    def _read_classes(self) -> dict[int, str]:
        classes = {}
        for line in (self.list_dir / "classInd.txt").read_text().splitlines():
            if line.strip():
                idx, name = line.split()
                classes[int(idx) - 1] = name
        return classes

    def _read_samples(self) -> list[VideoSample]:
        list_name = "testlist" if self.split == "test" else "trainlist"
        lines = [
            line.split()[0]
            for line in (self.list_dir / f"{list_name}{self.fold:02d}.txt").read_text().splitlines()
            if line.strip()
        ]
        if self.split != "test":
            random.Random(VAL_SEED).shuffle(lines)
            n_val = int(VAL_FRACTION * len(lines))
            lines = lines[:n_val] if self.split == "val" else lines[n_val:]

        name_to_idx = {v: k for k, v in self._classes.items()}
        lengths = self._frame_counts(lines)
        return [
            VideoSample(self.root / "videos" / rel, 0, lengths[rel] - 1, name_to_idx[Path(rel).parent.name])
            for rel in lines
        ]

    def _frame_counts(self, rel_paths: list[str]) -> dict[str, int]:
        """Frame counts, cached next to the data so the videos are only opened once."""
        cache_file = self.root / ".frame_counts.json"
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        missing = [p for p in rel_paths if p not in cache]
        for rel in tqdm(missing, desc=f"UCF101 {self.split}: counting frames", disable=not missing):
            cache[rel] = count_frames(self.root / "videos" / rel)
        if missing:
            cache_file.write_text(json.dumps(cache))
        return {p: cache[p] for p in rel_paths}
