"""Score every layer of a trained model by removing it (Sec. 3.3, Fig. 1).

The paper computes the scores on the training set:

    python scripts/layer_relevance.py --config configs/ucf101.yaml \
        --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/layer_relevance.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtprune.data import build_loader  # noqa: E402
from vtprune.importance import layer_relevance  # noqa: E402
from vtprune.models import load_checkpoint  # noqa: E402
from vtprune.utils import get_device, load_config, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, help="score on a subset, for a quick look")
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    args = parser.parse_args()

    cfg = load_config(args.config, args.data_root)
    device = get_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    # evaluation transforms (centre crop) and a fixed order, also on the training split
    loader = build_loader(cfg, args.split, shuffle=False, batch_size=args.batch_size, augment=False)

    scores = layer_relevance(model, loader, device, max_batches=args.max_batches)
    scores.meta["split"] = args.split
    write_json(args.out, scores.to_dict())

    order = scores.relevance.argsort()
    print(f"{'layer':>5}  {'R':>8}  {'JSD':>8}  {'dProb':>8}")
    for i in order.tolist():
        print(f"{scores.meta['layers'][i]:>5}  {scores.relevance[i]:8.4f}  {scores.jsd[i]:8.4f}  {scores.delta_prob[i]:8.4f}")
    print(f"protected (not removable): {scores.meta['protected']}")


if __name__ == "__main__":
    main()
