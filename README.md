# Importance-Guided Interpretability and Pruning for Video Transformers

Code for the WACV 2025 paper **[Importance-Guided Interpretability and Pruning for Video Transformers in Driver Action Recognition](https://openaccess.thecvf.com/content/WACV2025/html/Palenzuela_Importance-Guided_Interpretability_and_Pruning_for_Video_Transformers_in_Driver_Action_WACV_2025_paper.html)**
Raquel Panadero, Dominik Schörkhuber, Margrit Gelautz · Computer Vision Lab, TU Wien

[[Paper (PDF)]](https://openaccess.thecvf.com/content/WACV2025/papers/Palenzuela_Importance-Guided_Interpretability_and_Pruning_for_Video_Transformers_in_Driver_Action_WACV_2025_paper.pdf) · [[Citation]](#citation)

Video transformers are accurate action recognisers, but they are hard to interpret and expensive to run, two
problems that matter for driver monitoring in cars. We measure how much each attention head and each layer
contributes to the prediction, and use those scores to:

- **interpret** the model: the most important heads attend to the cues that define an action (a phone, a bottle
  near the mouth) and to the few frames where it happens;
- **prune** it: removing the least relevant layers cuts **23.5 % of the FLOPs of Video Swin with less than 1 % loss in
  top-1 accuracy**, with no fine-tuning afterwards.

![Layer pruning pipeline](assets/pipeline.png)

## Method

**Head importance (Sec. 3.2).** Remove one head at a time (its output `H_h` is set to zero) and compare the
model's class probabilities before (`P`) and after (`P'`):

- `JSD = JSD(P || P')`: Jensen-Shannon divergence, in [0, 1];
- `ΔProb = |P[y] - P'[y]|`: change in the probability of the true class.

**Layer pruning (Sec. 3.3).** Remove one whole layer at a time, keeping the other weights, and score it with
`R = (JSD + ΔProb) / 2` averaged over the training set. Then drop the `k` layers with the lowest (or, as a
control, the highest) `R`. The pruned model is used as is.

## Results

Top-1 accuracy (%) on the test sets after pruning `k` layers without fine-tuning (Table 1 in the paper). Δ is the
change in FLOPs.

| Model | Baseline DAI / UCF101 | Prune lowest-R layers | Prune highest-R layers |
|---|---|---|---|
| TimeSformer (12 layers, 392.5 GFLOPs) | 85.87 / 91.01 | k=1: 90.08 / 87.31 (−8.5 %) | k=1: 9.78 / 6.85 (−8.5 %) |
| Video Swin-S (24 layers, 83.1 GFLOPs) | 88.97 / 91.22 | k=6: **88.04 / 86.07 (−23.5 %)** | k=6: 3.26 / 4.62 (−27.5 %) |
| MViTv2-S (16 layers, 64.5 GFLOPs) | 90.76 / 94.00 | k=5: **86.96 / 91.11 (−25.6 %)** | k=5: 25.00 / 28.07 (−28.4 %) |

Pruning the least relevant layers costs little; pruning the most relevant ones collapses the model. The first
layers and the last ones are consistently the most relevant, and the least relevant are in the middle.

> **About these numbers.** They are the results reported in the paper. This repository is a cleaned-up
> reimplementation of the original research code, and the original trained checkpoints were not kept. The model
> structure, parameter counts and FLOPs match the paper (within 0.5 %), and the method is covered by unit tests,
> but the accuracies above have not yet been re-run with this code.

## Installation

```bash
git clone https://github.com/raquelpanapalen/video-transformer-pruning.git
cd video-transformer-pruning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.15, torchvision 0.29 and transformers 5.26. The models
are the stock [torchvision](https://pytorch.org/vision/stable/models.html#video-classification) Video Swin-S and
MViTv2-S and the [Hugging Face](https://huggingface.co/facebook/timesformer-base-finetuned-k400) TimeSformer, all
initialised from Kinetics-400. Head masking, layer removal and attention capture are done with hooks, so no
library code is patched.

## Data

**UCF101.** Download [`UCF101.rar`](https://www.crcv.ucf.edu/data/UCF101/UCF101.rar) and the
[train/test splits](https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip) and arrange them as:

```
data/UCF101/
├── videos/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi ...
└── ucfTrainTestlist/{classInd.txt, trainlist01.txt, testlist01.txt}
```

We use split 1; 10 % of the training list (fixed seed) is held out for validation.

**DriverActionInsight (DAI).** DAI was recorded at TU Wien with 20 subjects performing 20 driver actions (1,302
clips, near-infrared camera at the rear-view mirror). It contains personal data and is **not publicly available**.
The loader in [`vtprune/data/dai.py`](vtprune/data/dai.py) is included for people with access to it.

## Usage

Every step of the paper is a script; all of them take `--config` and print a summary. The commands below use
UCF101 and Video Swin (`--model` also accepts `timesformer` and `mvit`).

```bash
# 1. Fine-tune from Kinetics-400 (40 epochs, batch 8, Adam, lr 2e-5)
python scripts/train.py --config configs/ucf101.yaml --model videoswin --out runs/ucf101_videoswin
#    on a smaller GPU, add --batch-size 2: gradients are accumulated to keep the effective batch at 8

# 2. Score every layer on the training set
python scripts/layer_relevance.py --config configs/ucf101.yaml \
    --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/layer_relevance.json

# 3. Prune the k least / most relevant layers and evaluate (Tables 1 and 2)
python scripts/prune.py --config configs/ucf101.yaml \
    --checkpoint runs/ucf101_videoswin/best.pt --relevance runs/ucf101_videoswin/layer_relevance.json \
    --num-layers 1 2 3 6 8 --out runs/ucf101_videoswin/pruning.json

# 4. Importance of every attention head (whole test set, or one class with --class-name)
python scripts/head_importance.py --config configs/ucf101.yaml \
    --checkpoint runs/ucf101_videoswin/best.pt --out runs/ucf101_videoswin/heads

# 5. Show what chosen heads attend to (Figs. 3 and 4)
python scripts/visualize_heads.py --config configs/ucf101.yaml \
    --checkpoint runs/ucf101_videoswin/best.pt --layer 22 --heads 1 5 --index 0 \
    --out runs/ucf101_videoswin/attention.png
```

The same operations are available from Python:

```python
from vtprune import load_checkpoint, layer_relevance, select_layers

model, _ = load_checkpoint("runs/ucf101_videoswin/best.pt")
scores = layer_relevance(model, train_loader)        # JSD, ΔProb and R per layer
smaller = model.prune_layers(select_layers(scores, k=6, mode="low"))

with model.mask_heads({22: [1]}):                    # ablate head 1 of layer 22
    logits = model(clips)                            # clips: (B, T, C, H, W)
```

Layers are numbered globally from 0 (Video Swin 0-23, MViT 0-15, TimeSformer 0-11). MViT layers 1, 3 and 14 open a
new stage and change the tensor shape, so they are never pruned. TimeSformer has separate temporal and spatial
attention in every layer; its head scripts take `--kind temporal|spatial`.

## Run on a Colab GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raquelpanapalen/video-transformer-pruning/blob/main/notebooks/colab.ipynb)

[`notebooks/colab.ipynb`](notebooks/colab.ipynb) runs the whole pipeline on a Colab GPU: it clones this repository,
downloads UCF101, and calls the scripts above. Open it in the browser with the badge, or from VS Code with the
[Colab extension](https://marketplace.visualstudio.com/items?itemName=Google.colab) (*Select Kernel → Colab*). Outputs
are kept on Google Drive and training resumes after a disconnect (`scripts/train.py --resume`).

## Repository layout

```
vtprune/
├── models/        # TimeSformer, Video Swin, MViT wrappers: head masking, layer removal, attention maps
├── metrics.py     # JSD, ΔProb, relevance R
├── importance.py  # head importance, layer relevance, layer selection
├── complexity.py  # parameter and FLOP counts
├── train.py       # fine-tuning and evaluation loop
├── logs.py        # logging setup for the scripts
└── data/          # UCF101 and DAI loaders, clip sampling
scripts/           # one script per experiment
configs/           # dataset and training settings from the paper
notebooks/         # Colab notebook that runs the scripts on a GPU
tests/             # unit tests (pytest), no downloads or GPU needed
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Citation

```bibtex
@InProceedings{Panadero_2025_WACV,
    author    = {Panadero, Raquel and Sch\"orkhuber, Dominik and Gelautz, Margrit},
    title     = {Importance-Guided Interpretability and Pruning for Video Transformers in Driver Action Recognition},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    year      = {2025},
    pages     = {5295-5304}
}
```

## Acknowledgements

This work was funded by the research projects "SyntheticCabin" (Austrian Research Promotion Agency and Austrian
Ministry of Climate Action, Mobility of the Future programme, FFG grant no. 884336) and "Empathic Vehicle" (Vienna
Business Agency, Tech4People programme, WAW grant no. 4998519).

Released under the [MIT License](LICENSE).
