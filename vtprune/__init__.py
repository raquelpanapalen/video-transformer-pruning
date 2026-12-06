"""Importance-guided interpretability and layer pruning for video transformers (WACV 2025)."""

from .importance import Scores, head_importance, layer_relevance, select_layers
from .models import build_model, load_checkpoint, save_checkpoint

__version__ = "1.0.0"
__all__ = [
    "Scores",
    "build_model",
    "head_importance",
    "layer_relevance",
    "load_checkpoint",
    "save_checkpoint",
    "select_layers",
]
