"""Fine-tune a Kinetics-400 video transformer on UCF101 or DAI.

    python scripts/train.py --config configs/ucf101.yaml --model videoswin --out runs/ucf101_videoswin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import build_loader  # noqa: E402
from vtprune.models import MODELS, build_model, load_checkpoint, save_checkpoint  # noqa: E402
from vtprune.train import evaluate, run_epoch  # noqa: E402
from vtprune.utils import get_device, load_config, seed_everything, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--out", required=True, help="output folder for best.pt and metrics.json")
    parser.add_argument("--data-root", help="override data.root from the config")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--batch-size", type=int, help="clips per step; the effective batch size is kept "
                        "at train.batch_size through gradient accumulation (for small GPUs)")
    parser.add_argument("--device")
    args = parser.parse_args()

    cfg = load_config(args.config, args.data_root)
    epochs = args.epochs or cfg["train"]["epochs"]
    seed_everything(cfg["train"]["seed"])
    device = get_device(args.device)
    out = Path(args.out)

    effective = cfg["train"]["batch_size"]
    step_size = args.batch_size or effective
    if effective % step_size:
        sys.exit(f"--batch-size must divide train.batch_size ({effective})")
    accumulate = effective // step_size
    loaders = {split: build_loader(cfg, split, batch_size=step_size) for split in ("train", "val", "test")}
    classes = loaders["train"].dataset.classes
    num_frames = cfg["data"]["num_frames"]

    model = build_model(args.model, len(classes), num_frames=num_frames).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        train_m = run_epoch(model, loaders["train"], device, optimizer, desc=f"train {epoch}/{epochs}",
                            accumulate=accumulate)
        val_m = evaluate(model, loaders["val"], device, desc=f"val {epoch}/{epochs}")
        history.append({"epoch": epoch, "train": train_m, "val": val_m})
        print(f"epoch {epoch}: train loss {train_m['loss']:.4f} top1 {train_m['top1']:.2f} | "
              f"val loss {val_m['loss']:.4f} top1 {val_m['top1']:.2f}")
        if val_m["top1"] > best:
            best = val_m["top1"]
            save_checkpoint(out / "best.pt", model, classes, num_frames=num_frames,
                            dataset=cfg["data"]["dataset"], epoch=epoch, val_top1=best)
        write_json(out / "metrics.json", {"history": history})

    model, _ = load_checkpoint(out / "best.pt", device)
    test_m = evaluate(model, loaders["test"], device, desc="test")
    print(f"test top1 {test_m['top1']:.2f} top5 {test_m['top5']:.2f}")
    write_json(out / "metrics.json", {"history": history, "test": test_m})


if __name__ == "__main__":
    main()
