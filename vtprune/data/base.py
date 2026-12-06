from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class VideoSample:
    video_file: Path
    start: int  # first frame (inclusive)
    end: int  # last frame (inclusive)
    label: int


class VideoSource(ABC):
    """A dataset split: a list of annotated clips and the class names."""

    @abstractmethod
    def samples(self) -> list[VideoSample]: ...

    @abstractmethod
    def classes(self) -> dict[int, str]: ...


def read_frames(video_file: Path, frame_indices: np.ndarray) -> list[Image.Image]:
    """Decode the requested frames (sorted, may repeat) in one pass over the video.

    Seeks to the keyframe before the first wanted frame, so clips from long recordings
    do not decode the whole video.
    """
    wanted = {int(i) for i in frame_indices}
    first, last = min(wanted), max(wanted)
    frames: dict[int, Image.Image] = {}
    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 25)
        time_base = float(stream.time_base)
        start_pts = stream.start_time or 0
        if first > 0:
            container.seek(int(first / fps / time_base) + start_pts, stream=stream, backward=True)
        for i, frame in enumerate(container.decode(stream)):
            idx = round((frame.pts - start_pts) * time_base * fps) if frame.pts is not None else i
            if idx in wanted:
                frames[idx] = frame.to_image()
            if idx >= last:
                break
    if not frames:
        raise RuntimeError(f"Could not decode frames from {video_file}")
    # clips that end early (bad frame counts in the container) reuse the last decoded frame
    available = sorted(frames)
    return [frames.get(int(i), frames[available[-1]]) for i in frame_indices]


def count_frames(video_file: Path) -> int:
    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(stream))


class ClipDataset(Dataset):
    """Turns a :class:`VideoSource` into ``(clip, label)`` pairs.

    Clips are ``num_frames`` frames sampled evenly over the annotated segment, resized to
    ``resize`` x ``resize``, cropped to ``crop`` (random for training, centre otherwise)
    and normalised with ImageNet statistics. Output shape: ``(T, 3, crop, crop)``.
    """

    def __init__(
        self,
        source: VideoSource,
        train: bool,
        num_frames: int = 16,
        resize: int = 256,
        crop: int = 224,
    ) -> None:
        self.items = source.samples()
        self.classes = source.classes()
        self.num_frames = num_frames
        self.resize = resize
        crop_t = T.RandomCrop(crop) if train else T.CenterCrop(crop)
        self.transform = T.Compose([crop_t, T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self) -> int:
        return len(self.items)

    def frame_indices(self, sample: VideoSample) -> np.ndarray:
        return np.round(np.linspace(sample.start, sample.end, self.num_frames)).astype(int)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self.items[idx]
        frames = read_frames(sample.video_file, self.frame_indices(sample))
        clip = torch.stack(
            [T.functional.pil_to_tensor(f.convert("RGB").resize((self.resize, self.resize))) for f in frames]
        ).float() / 255.0
        return self.transform(clip), sample.label

    @staticmethod
    def denormalize(clip: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return (clip.cpu() * std + mean).clamp(0, 1)
