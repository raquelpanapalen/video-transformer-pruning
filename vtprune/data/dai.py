"""DriverActionInsight (DAI): in-cabin driver actions recorded at TU Wien.

DAI is not public. This loader is included so the paper's DAI experiments can be
re-run by people with access to the data. It reads FEVA annotation files (JSON) and
the centre (rear-view mirror, near-infrared) camera videos::

    <root>/annotations/annotation_<video_id>.dat
    <root>/videos/<video_id>/center/output.mp4

Splits are by subject, so nobody appears in two splits (Sec. 4.1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import av

from .base import VideoSample, VideoSource

CLASSES = [
    "Coughing-Yawning-Sneezing",
    "Working-on-laptop",
    "Put-onoff-jacket",
    "Glovebox",
    "Talking",
    "Drowsy",
    "Adjust-side-mirror",
    "Steering",
    "Sunblinds",
    "Adjust-rear-mirror",
    "Talking-on-phone",
    "Switch-gear",
    "Reach-objects",
    "Seatbelt",
    "Adjust-radio",
    "Read-paper",
    "Eating-drinking",
    "Sunglasses",
    "Texting-on-phone",
    "Blow-nose",
]
MERGED = {"Coughing": "Coughing-Yawning-Sneezing", "Yawning": "Coughing-Yawning-Sneezing", "Sneezing": "Coughing-Yawning-Sneezing"}

SUBJECT_SPLITS = {
    "train": list(range(1, 15)),
    "val": [15, 16, 17],
    "test": [18, 19, 20],
}


@dataclass
class FevaSegment:
    track: int
    start_ms: int
    end_ms: int
    name: str


def read_feva(path: Path) -> tuple[dict[str, int], list[FevaSegment]]:
    """Return ``({track name: track id}, segments)`` from a FEVA annotation file."""
    data = json.loads(Path(path).read_text())
    tracks = {name: int(value[0]) for name, value in data["header"]["labels"].items()}
    segments = [FevaSegment(int(v[0]), int(v[1]), int(v[2]), v[3]) for v in data["data"].values()]
    return tracks, segments


class DAI(VideoSource):
    def __init__(
        self,
        root: str | Path,
        split: str,
        camera: str = "center",
        annotations_dir: str = "annotations",
        videos_dir: str = "videos",
    ) -> None:
        if split not in SUBJECT_SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        self.root = Path(root)
        self.split = split
        self.camera = camera
        self.annotations_dir = self.root / annotations_dir
        self.videos_dir = self.root / videos_dir
        subjects = {f"Testperson {i}" for i in SUBJECT_SPLITS[split]}
        self._samples = [s for s, subject in self._read_all() if subject in subjects]

    def classes(self) -> dict[int, str]:
        return dict(enumerate(CLASSES))

    def samples(self) -> list[VideoSample]:
        return self._samples

    def _read_all(self) -> list[tuple[VideoSample, str]]:
        out = []
        files = sorted(self.annotations_dir.glob("annotation_*.dat"))
        if not files:
            raise FileNotFoundError(f"No FEVA annotation files in {self.annotations_dir}")
        for ann_file in files:
            video_id = ann_file.stem.split("_", 1)[1]
            video_file = self.videos_dir / video_id / self.camera / "output.mp4"
            tracks, segments = read_feva(ann_file)
            actions = [s for s in segments if s.track == tracks["Scenarios"]]
            subjects = [s for s in segments if s.track == tracks["Testperson"]]

            with av.open(str(video_file)) as container:
                fps = float(container.streams.video[0].average_rate)

            for action in actions:
                label = action.name.replace(" ", "-")
                label = MERGED.get(label, label)
                if label not in CLASSES:
                    continue  # actions outside the 20 studied classes
                middle = (action.start_ms + action.end_ms) // 2
                subject = next((s.name for s in subjects if s.start_ms <= middle <= s.end_ms), None)
                if subject is None:
                    raise ValueError(f"{ann_file.name}: no subject annotated at {middle} ms")
                start = int(action.start_ms / 1000 * fps)
                end = max(start, int(action.end_ms / 1000 * fps))
                out.append((VideoSample(video_file, start, end, CLASSES.index(label)), subject))
        return out
