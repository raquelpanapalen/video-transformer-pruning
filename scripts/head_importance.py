"""One-head ablations: importance of every attention head (Sec. 3.2).

Scores the whole split (or a single class with --class-name) and saves the scores plus a
layer x head heatmap of the relevance R.

    python scripts/head_importance.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/heads
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import build_loader  # noqa: E402
from vtprune.importance import head_importance  # noqa: E402
from vtprune.models import load_checkpoint  # noqa: E402
from vtprune.utils import get_device, load_config, write_json  # noqa: E402


def plot_heads(scores, model, path: Path, title: str) -> None:
    layers = model.num_layers()
    max_heads = max(model.num_heads(i) for i in range(layers))
    grid = np.full((layers, max_heads), np.nan)
    values = iter(scores.relevance.tolist())
    for layer in range(layers):
        for head in range(model.num_heads(layer)):
            grid[layer, head] = next(values)
    fig, ax = plt.subplots(figsize=(max(4, max_heads * 0.45), max(4, layers * 0.3)))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="relevance R")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--class-name", help="only score clips of this class")
    parser.add_argument("--kind", choices=["temporal", "spatial"], help="TimeSformer only")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    loader = build_loader(cfg, args.split, shuffle=False, batch_size=args.batch_size, augment=False)

    suffix = ""
    if args.class_name:
        names = {v: k for k, v in loader.dataset.classes.items()}
        if args.class_name not in names:
            sys.exit(f"Unknown class {args.class_name!r}")
        idx = [i for i, s in enumerate(loader.dataset.items) if s.label == names[args.class_name]]
        loader = DataLoader(Subset(loader.dataset, idx), batch_size=args.batch_size,
                            num_workers=loader.num_workers)
        suffix = f"_{args.class_name}"

    kinds = [args.kind] if args.kind else model.head_kinds()
    out = Path(args.out)
    for kind in kinds:
        scores = head_importance(model, loader, device, kind=kind, max_batches=args.max_batches)
        scores.meta.update(split=args.split, class_name=args.class_name)
        name = f"head_importance{'_' + kind if kind else ''}{suffix}"
        write_json(out / f"{name}.json", scores.to_dict())
        plot_heads(scores, model, out / f"{name}.png", f"{model.name} {kind or ''} {args.class_name or args.split}")
        top = scores.relevance.argsort(descending=True)[:10].tolist()
        print(f"most relevant heads ({kind or 'all'}): " + ", ".join(f"{scores.units[i]} ({scores.relevance[i]:.3f})" for i in top))


if __name__ == "__main__":
    main()
