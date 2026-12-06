"""Fine-tune a Kinetics-400 video transformer on UCF101 or DAI.

    python scripts/train.py --config configs/ucf101.yaml --model videoswin --out runs/ucf101_videoswin

Writes best.pt (best validation top-1), last.pt (to resume), metrics.json and train.log to --out.
If a run is interrupted (e.g. a Colab session ends), run the same command with --resume.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from tqdm.contrib.logging import logging_redirect_tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.complexity import count_gflops, count_parameters  # noqa: E402
from vtprune.data import build_loader  # noqa: E402
from vtprune.logs import format_duration, log_dataset, log_run_header, setup_logging  # noqa: E402
from vtprune.models import MODELS, build_model, load_checkpoint, save_checkpoint  # noqa: E402
from vtprune.train import evaluate, run_epoch  # noqa: E402
from vtprune.utils import get_device, load_config, seed_everything, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--out", required=True, help="output folder for best.pt, metrics.json and train.log")
    parser.add_argument("--data-root", help="override data.root from the config")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--batch-size", type=int, help="clips per step; the effective batch size is kept "
                        "at train.batch_size through gradient accumulation (for small GPUs)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in --out if it exists")
    parser.add_argument("--log-every", type=int, default=50, help="log running metrics every N batches (0: off)")
    parser.add_argument("--device")
    args = parser.parse_args()

    out = Path(args.out)
    log = setup_logging(out / "train.log")
    cfg = load_config(args.config, args.data_root)
    epochs = args.epochs or cfg["train"]["epochs"]
    seed_everything(cfg["train"]["seed"])
    device = get_device(args.device)
    log_run_header("train.py", args, cfg, device)

    effective = cfg["train"]["batch_size"]
    step_size = args.batch_size or effective
    if effective % step_size:
        sys.exit(f"--batch-size must divide train.batch_size ({effective})")
    accumulate = effective // step_size
    log.info("batch: %d clips per step x %d accumulation steps = effective batch %d",
             step_size, accumulate, effective)

    loaders = {split: build_loader(cfg, split, batch_size=step_size) for split in ("train", "val", "test")}
    for split, loader in loaders.items():
        log_dataset(split, loader)
    classes = loaders["train"].dataset.classes
    num_frames = cfg["data"]["num_frames"]

    model = build_model(args.model, len(classes), num_frames=num_frames).to(device)
    log.info("model %s: %d layers, %.2fM parameters, %.2f GFLOPs per clip (Kinetics-400 init)",
             model.name, model.num_layers(), count_parameters(model) / 1e6, count_gflops(model, num_frames))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    log.info("optimizer: Adam, lr %g, %d epochs", cfg["train"]["lr"], epochs)

    history, best, first_epoch = [], -1.0, 1
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["model"] != model.name:
            sys.exit(f"{last_path} is a {state['model']} run, not {model.name}")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        history, best, first_epoch = state["history"], state["best"], state["epoch"] + 1
        log.info("resuming from %s: epoch %d done, best val top-1 %.2f%%", last_path, state["epoch"], best)
    elif args.resume:
        log.info("--resume: no %s yet, starting from scratch", last_path)
    if first_epoch > epochs:
        log.info("all %d epochs already done", epochs)

    run_start = time.time()
    with logging_redirect_tqdm(loggers=[log]):
        for epoch in range(first_epoch, epochs + 1):
            train_m = run_epoch(model, loaders["train"], device, optimizer, desc=f"train {epoch}/{epochs}",
                                accumulate=accumulate, log_every=args.log_every)
            val_m = evaluate(model, loaders["val"], device, desc=f"val {epoch}/{epochs}")
            history.append({"epoch": epoch, "train": train_m, "val": val_m})
            elapsed = time.time() - run_start
            log.info(
                "epoch %d/%d | train loss %.4f top-1 %.2f%% | val loss %.4f top-1 %.2f%% top-5 %.2f%% | "
                "%s (%.2f clips/s) | eta %s",
                epoch, epochs, train_m["loss"], train_m["top1"], val_m["loss"], val_m["top1"], val_m["top5"],
                format_duration(train_m["seconds"] + val_m["seconds"]), train_m["clips"] / train_m["seconds"],
                format_duration(elapsed / (epoch - first_epoch + 1) * (epochs - epoch)),
            )
            if val_m["top1"] > best:
                log.info("new best validation top-1 %.2f%% (was %.2f%%), saving %s",
                         val_m["top1"], max(best, 0), out / "best.pt")
                best = val_m["top1"]
                save_checkpoint(out / "best.pt", model, classes, num_frames=num_frames,
                                dataset=cfg["data"]["dataset"], epoch=epoch, val_top1=best)
            write_json(out / "metrics.json", {"history": history})
            _save_atomic({
                "model": model.name, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(), "history": history, "best": best, "epoch": epoch,
            }, last_path)
            log.info("saved %s (resume point after epoch %d)", last_path, epoch)

        if not (out / "best.pt").exists():
            sys.exit(f"no {out / 'best.pt'} to test")
        model, ckpt = load_checkpoint(out / "best.pt", device)
        log.info("testing the best checkpoint (epoch %d)", ckpt["epoch"])
        test_m = evaluate(model, loaders["test"], device, desc="test")
    log.info("test top-1 %.2f%% | top-5 %.2f%% | loss %.4f | %d clips",
             test_m["top1"], test_m["top5"], test_m["loss"], test_m["clips"])
    write_json(out / "metrics.json", {"history": history, "test": test_m, "best_epoch": ckpt["epoch"]})
    log.info("done in %s, outputs in %s", format_duration(time.time() - run_start), out)


def _save_atomic(obj, path: Path) -> None:
    """Write to a temporary file first, so an interrupted save never corrupts the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


if __name__ == "__main__":
    main()
