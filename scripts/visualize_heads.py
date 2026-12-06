"""Overlay the attention of chosen heads on the frames of one clip (Figs. 3 and 4).

    python scripts/visualize_heads.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt --index 0 --layer 22 --heads 1 5 \
        --out runs/ucf101_videoswin/attention.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import ClipDataset, build_loader  # noqa: E402
from vtprune.logs import log_run_header, setup_logging  # noqa: E402
from vtprune.models import load_checkpoint  # noqa: E402
from vtprune.utils import get_device, load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--heads", type=int, nargs="+", required=True)
    parser.add_argument("--index", type=int, default=0, help="clip index in the split")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--kind", default="spatial", choices=["temporal", "spatial"], help="TimeSformer only")
    parser.add_argument("--frames", type=int, default=8, help="number of frames to show")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    log = setup_logging(Path(args.out).with_suffix(".log"))
    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    log_run_header("visualize_heads.py", args, cfg, device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    bad = [h for h in args.heads if not 0 <= h < model.num_heads(args.layer)]
    if bad:
        sys.exit(f"layer {args.layer} of {model.name} has {model.num_heads(args.layer)} heads, got {bad}")
    dataset = build_loader(cfg, args.split, shuffle=False, batch_size=1, augment=False).dataset

    clip, label = dataset[args.index]
    x = clip.unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = model(x).softmax(-1)[0]
    pred = probs.argmax().item()
    log.info("clip %d of %s: true %s, predicted %s (p=%.3f)", args.index, args.split,
             ckpt["classes"][label], ckpt["classes"][pred], probs[pred].item())
    maps = model.head_attention_maps(x, args.layer, kind=args.kind if model.name == "timesformer" else None)
    t, h, w = clip.shape[0], clip.shape[2], clip.shape[3]
    # upsample (heads, T', H', W') to the input resolution
    maps = F.interpolate(maps.unsqueeze(1).float(), size=(t, h, w), mode="nearest").squeeze(1)

    frames = ClipDataset.denormalize(clip)
    shown = torch.linspace(0, t - 1, min(args.frames, t)).round().long().tolist()
    fig, axes = plt.subplots(len(args.heads) + 1, len(shown), figsize=(2 * len(shown), 2 * (len(args.heads) + 1)), squeeze=False)
    for j, f in enumerate(shown):
        axes[0, j].imshow(frames[f].permute(1, 2, 0))
        axes[0, j].set_title(f"frame {f}", fontsize=8)
        for i, head in enumerate(args.heads):
            m = maps[head]
            axes[i + 1, j].imshow(frames[f].permute(1, 2, 0))
            axes[i + 1, j].imshow(m[f], cmap="viridis", alpha=0.6, vmin=m.min().item(), vmax=m.max().item())
            if j == 0:
                axes[i + 1, j].set_ylabel(f"L{args.layer} H{head}", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    classes = ckpt["classes"]
    fig.suptitle(f"{model.name}: true {classes[label]}, predicted {classes[pred]}", fontsize=10)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    log.info("saved %s (layer %d, heads %s)", args.out, args.layer, args.heads)


if __name__ == "__main__":
    main()
