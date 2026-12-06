"""One-head ablations: importance of every attention head (Sec. 3.2).

Scores the whole split (or a single class with --class-name) and saves the scores plus a
layer x head heatmap of the relevance R.

    python scripts/head_importance.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/heads
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from tqdm.contrib.logging import logging_redirect_tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import build_loader, random_subset  # noqa: E402
from vtprune.importance import head_importance  # noqa: E402
from vtprune.logs import format_duration, log_dataset, log_run_header, setup_logging  # noqa: E402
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
    parser.add_argument("--max-batches", type=int,
                        help="score a random subset of this many batches (fixed seed), for a quick look")
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    out = Path(args.out)
    log = setup_logging(out / "head_importance.log")
    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    log_run_header("head_importance.py", args, cfg, device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    log.info("checkpoint %s: %s, epoch %s, %d layers, %d heads in total", args.checkpoint, model.name,
             ckpt.get("epoch"), model.num_layers(), sum(model.num_heads(i) for i in range(model.num_layers())))
    loader = build_loader(cfg, args.split, shuffle=False, batch_size=args.batch_size, augment=False)
    log_dataset(args.split, loader)

    suffix = ""
    if args.class_name:
        names = {v: k for k, v in loader.dataset.classes.items()}
        if args.class_name not in names:
            sys.exit(f"Unknown class {args.class_name!r}")
        idx = [i for i, s in enumerate(loader.dataset.items) if s.label == names[args.class_name]]
        subset = Subset(loader.dataset, idx)
        subset.classes = loader.dataset.classes
        loader = DataLoader(subset, batch_size=args.batch_size, num_workers=loader.num_workers)
        log_dataset(f"class {args.class_name}", loader)
        suffix = f"_{args.class_name}"
    if args.max_batches and args.max_batches < len(loader):
        loader = random_subset(loader, args.max_batches)
        log_dataset(f"random subset (--max-batches {args.max_batches})", loader)

    kinds = [args.kind] if args.kind else model.head_kinds()
    start = time.time()
    for kind in kinds:
        with logging_redirect_tqdm(loggers=[log]):
            scores = head_importance(model, loader, device, kind=kind)
        scores.meta.update(split=args.split, class_name=args.class_name)
        name = f"head_importance{'_' + kind if kind else ''}{suffix}"
        write_json(out / f"{name}.json", scores.to_dict())
        plot_heads(scores, model, out / f"{name}.png", f"{model.name} {kind or ''} {args.class_name or args.split}")
        log.info("saved %s and %s", out / f"{name}.json", out / f"{name}.png")
    log.info("done in %s", format_duration(time.time() - start))


if __name__ == "__main__":
    main()
