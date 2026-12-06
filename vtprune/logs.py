"""Logging for the scripts: timestamped lines on the terminal and in a log file."""

from __future__ import annotations

import json
import logging
import platform
import sys
from pathlib import Path

import torch

logger = logging.getLogger("vtprune")

_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Log to stderr and, if given, to ``log_file`` (appending). Returns the package logger."""
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    formatter = logging.Formatter(_FORMAT, _DATEFMT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def log_run_header(script: str, args, cfg: dict | None, device: torch.device) -> None:
    """Log what is being run, with which settings, on which machine."""
    logger.info("=" * 70)
    logger.info("%s", script)
    logger.info("command: %s", " ".join(sys.argv))
    logger.info("arguments: %s", json.dumps(vars(args), default=str))
    if cfg is not None:
        logger.info("config: %s", json.dumps(cfg, default=str))
    logger.info(
        "python %s | torch %s | device %s%s",
        platform.python_version(),
        torch.__version__,
        device,
        f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "",
    )


def log_dataset(name: str, loader) -> None:
    dataset = loader.dataset
    logger.info(
        "%s: %d clips, %d classes, %d batches of %d",
        name,
        len(dataset),
        len(dataset.classes),
        len(loader),
        loader.batch_size,
    )


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"
