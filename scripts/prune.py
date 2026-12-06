"""Prune the least (or most) relevant layers and evaluate, as in Tables 1 and 2.

No fine-tuning after pruning, as in the paper.

    python scripts/prune.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt \
        --relevance runs/ucf101_videoswin/layer_relevance.json \
        --num-layers 1 2 3 6 8 --out runs/ucf101_videoswin/pruning.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.complexity import count_gflops, count_parameters  # noqa: E402
from vtprune.data import build_loader  # noqa: E402
from vtprune.importance import Scores, select_layers  # noqa: E402
from vtprune.logs import format_duration, log_dataset, log_run_header, setup_logging  # noqa: E402
from vtprune.models import load_checkpoint  # noqa: E402
from vtprune.train import evaluate  # noqa: E402
from vtprune.utils import get_device, load_config, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--relevance", required=True, help="output of layer_relevance.py")
    parser.add_argument("--num-layers", type=int, nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", default=["low", "high"], choices=["low", "high"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    log = setup_logging(Path(args.out).with_suffix(".log"))
    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    log_run_header("prune.py", args, cfg, device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    log.info("checkpoint %s: %s, epoch %s", args.checkpoint, model.name, ckpt.get("epoch"))
    scores = Scores.from_dict(json.loads(Path(args.relevance).read_text()))
    log.info("relevance scores %s: %d layers scored on %d %s clips", args.relevance,
             len(scores.units), scores.num_samples, scores.meta.get("split", "?"))
    test = build_loader(cfg, "test", shuffle=False)
    log_dataset("test", test)
    frames = ckpt.get("num_frames", 16)
    start = time.time()

    with logging_redirect_tqdm(loggers=[log]):
        base_params, base_flops = count_parameters(model), count_gflops(model, frames)
        base = evaluate(model, test, device, desc="baseline")
        log.info("baseline: top-1 %.2f%% | %.2fM params | %.2f GFLOPs | %d layers",
                 base["top1"], base_params / 1e6, base_flops, model.num_layers())
        rows = [{"mode": "-", "num_pruned": 0, "layers": [], "top1": base["top1"],
                 "params": base_params, "gflops": base_flops, "params_delta": 0.0, "gflops_delta": 0.0}]

        runs = [(mode, k) for mode in args.modes for k in args.num_layers]
        for n, (mode, k) in enumerate(runs, start=1):
            layers = select_layers(scores, k, mode)
            log.info("[%d/%d] pruning the %d %s-relevance layers: %s", n, len(runs), k, mode, layers)
            pruned = model.prune_layers(layers)
            metrics = evaluate(pruned, test, device, desc=f"{mode} k={k}")
            params, flops = count_parameters(pruned), count_gflops(pruned, frames)
            row = {
                "mode": mode, "num_pruned": k, "layers": layers, "top1": metrics["top1"],
                "params": params, "gflops": flops,
                "params_delta": 100 * (params - base_params) / base_params,
                "gflops_delta": 100 * (flops - base_flops) / base_flops,
            }
            rows.append(row)
            log.info("[%d/%d] top-1 %.2f%% (%+.2f) | params %+.1f%% | FLOPs %+.1f%% | %s",
                     n, len(runs), row["top1"], row["top1"] - base["top1"], row["params_delta"],
                     row["gflops_delta"], format_duration(metrics["seconds"]))
            del pruned

    write_json(args.out, {"model": model.name, "dataset": ckpt.get("dataset"), "rows": rows})
    log.info("saved %s in %s", args.out, format_duration(time.time() - start))
    print(f"\n{model.name}: baseline {base['top1']:.2f}% top-1, {base_params / 1e6:.2f}M params, {base_flops:.2f} GFLOPs")
    print("| relevance | # pruned | layers | top-1 | params | FLOPs |\n|---|---|---|---|---|---|")
    for r in rows[1:]:
        print(f"| {r['mode']} | {r['num_pruned']} | {', '.join(map(str, r['layers']))} | {r['top1']:.2f} | "
              f"{r['params_delta']:+.1f}% | {r['gflops_delta']:+.1f}% |")

if __name__ == "__main__":
    main()
