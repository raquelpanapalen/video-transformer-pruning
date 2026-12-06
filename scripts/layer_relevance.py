"""Score every layer of a trained model by removing it (Sec. 3.3, Fig. 1).

The paper computes the scores on the training set:

    python scripts/layer_relevance.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/layer_relevance.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import build_loader, random_subset  # noqa: E402
from vtprune.importance import layer_relevance  # noqa: E402
from vtprune.logs import format_duration, log_dataset, log_run_header, setup_logging  # noqa: E402
from vtprune.models import load_checkpoint  # noqa: E402
from vtprune.utils import get_device, load_config, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int,
                        help="score a random subset of this many batches (fixed seed), for a quick look")
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    log = setup_logging(Path(args.out).with_suffix(".log"))
    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    log_run_header("layer_relevance.py", args, cfg, device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    log.info("checkpoint %s: %s, epoch %s, val top-1 %.2f%%", args.checkpoint, model.name,
             ckpt.get("epoch"), ckpt.get("val_top1", float("nan")))
    # evaluation transforms (centre crop) and a fixed order, also on the training split
    loader = build_loader(cfg, args.split, shuffle=False, batch_size=args.batch_size, augment=False)
    log_dataset(args.split, loader)
    if args.max_batches and args.max_batches < len(loader):
        loader = random_subset(loader, args.max_batches)
        log_dataset(f"{args.split} random subset (--max-batches {args.max_batches})", loader)
    protected = sorted(model.protected_layers())
    log.info("%d layers, %d removable%s", model.num_layers(), model.num_layers() - len(protected),
             f", protected (change the tensor shape): {protected}" if protected else "")

    start = time.time()
    with logging_redirect_tqdm(loggers=[log]):
        scores = layer_relevance(model, loader, device)
    scores.meta["split"] = args.split
    write_json(args.out, scores.to_dict())

    log.info("layers from least to most relevant:")
    log.info("%5s  %8s  %8s  %8s", "layer", "R", "JSD", "dProb")
    for i in scores.relevance.argsort().tolist():
        log.info("%5d  %8.4f  %8.4f  %8.4f", scores.meta["layers"][i], scores.relevance[i],
                 scores.jsd[i], scores.delta_prob[i])
    log.info("saved %s (%d clips, %s)", args.out, scores.num_samples, format_duration(time.time() - start))

if __name__ == "__main__":
    main()
