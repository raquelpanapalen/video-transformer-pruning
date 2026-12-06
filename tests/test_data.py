"""Data pipeline tests on tiny synthetic videos."""

import av
import numpy as np
import pytest
import torch

from vtprune.data import UCF101, ClipDataset
from vtprune.data.base import read_frames


def write_video(path, num_frames=40, size=32, fps=25):
    """Each frame shows its index in binary (8 black/white stripes), so frames can be identified."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.gop_size = 10  # keyframe every 10 frames, so seeking matters
        for i in range(num_frames):
            img = np.zeros((size, size, 3), dtype=np.uint8)
            for bit in range(8):
                if i >> bit & 1:
                    img[:, bit * size // 8:(bit + 1) * size // 8] = 255
            container.mux(stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
        container.mux(stream.encode())


def frame_index(image):
    luma = np.asarray(image.convert("L"), dtype=float)
    stripes = luma.reshape(luma.shape[0], 8, -1)[:, :, 1:-1].mean(axis=(0, 2))  # skip stripe edges
    return sum(1 << bit for bit in range(8) if stripes[bit] > 127)


def test_read_frames_returns_requested_frames(tmp_path):
    video = tmp_path / "v.avi"
    write_video(video)
    for indices in ([0, 5, 9], [12, 25, 39], [33, 33, 34]):
        frames = read_frames(video, np.array(indices))
        assert [frame_index(f) for f in frames] == indices


@pytest.fixture
def ucf_root(tmp_path):
    root = tmp_path / "UCF101"
    classes = ["ApplyEyeMakeup", "Biking", "Surfing"]
    lists = root / "ucfTrainTestlist"
    lists.mkdir(parents=True)
    (lists / "classInd.txt").write_text("".join(f"{i + 1} {c}\n" for i, c in enumerate(classes)))
    train, test = [], []
    for c in classes:
        for g in range(1, 6):
            rel = f"{c}/v_{c}_g{g:02d}_c01.avi"
            write_video(root / "videos" / rel, num_frames=20)
            (test if g == 5 else train).append(rel)
    (lists / "trainlist01.txt").write_text("".join(f"{r} 1\n" for r in train))
    (lists / "testlist01.txt").write_text("".join(f"{r}\n" for r in test))
    return root


def test_ucf101_splits_and_clips(ucf_root):
    splits = {s: UCF101(ucf_root, s) for s in ("train", "val", "test")}
    files = {s: {x.video_file for x in src.samples()} for s, src in splits.items()}
    assert len(files["test"]) == 3 and len(files["val"]) == 1 and len(files["train"]) == 11
    assert not (files["train"] & files["val"]) and not (files["train"] & files["test"])
    assert (ucf_root / ".frame_counts.json").exists()
    assert splits["test"].classes()[1] == "Biking"
    assert all(s.end == 19 for s in splits["test"].samples())

    dataset = ClipDataset(splits["train"], train=True, num_frames=8, resize=32, crop=24)
    clip, label = dataset[0]
    assert clip.shape == (8, 3, 24, 24)
    assert 0 <= label < 3
    assert torch.isfinite(clip).all()


def test_random_subset_is_fixed_and_spans_classes(ucf_root):
    from torch.utils.data import DataLoader

    from vtprune.data import random_subset

    dataset = ClipDataset(UCF101(ucf_root, "train"), train=False, num_frames=4, resize=32, crop=24)
    loader = DataLoader(dataset, batch_size=2)
    subset = random_subset(loader, max_batches=3)
    again = random_subset(loader, max_batches=3)
    assert subset.dataset.indices == again.dataset.indices  # same seed, same clips
    assert len(subset.dataset) == 6 and subset.dataset.classes == dataset.classes
    labels = {dataset.items[i].label for i in subset.dataset.indices}
    assert len(labels) > 1  # not just the first class
    assert random_subset(loader, max_batches=None) is loader
