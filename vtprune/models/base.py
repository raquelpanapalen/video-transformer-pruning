"""Common interface for the video transformers studied in the paper.

Every model is wrapped in a :class:`VideoTransformer`, which exposes its attention
layers as one flat, ordered list (TimeSformer: 12, Video Swin: 24, MViT: 16) and
offers the three operations the method needs:

* ``mask_heads``  - remove the contribution of single attention heads (Sec. 3.2),
* ``skip_layers`` - temporarily drop whole layers to score them (Sec. 3.3),
* ``prune_layers`` - permanently remove layers to get a smaller model.

All of this is done with hooks and module swaps on the stock torchvision /
Hugging Face models: no library file has to be patched.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


class VideoTransformer(nn.Module):
    """Base wrapper. Input videos are ``(B, T, C, H, W)``; the output is logits."""

    name: str = "base"

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    # ------------------------------------------------------------------ model specific
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def _stages(self) -> list[nn.Module]:
        """Containers (ModuleList / Sequential) holding the attention layers, in order."""
        raise NotImplementedError

    def _set_stage(self, index: int, container: nn.Module) -> None:
        raise NotImplementedError

    def num_heads(self, layer: int) -> int:
        raise NotImplementedError

    def head_kinds(self) -> list[str | None]:
        """Attention types inside one layer. Only TimeSformer has two (temporal, spatial)."""
        return [None]

    @contextmanager
    def _mask_layer_heads(self, layer: int, heads: list[int], kind: str | None) -> Iterator[None]:
        raise NotImplementedError
        yield  # pragma: no cover

    def protected_layers(self) -> set[int]:
        """Layers that cannot be removed without breaking tensor shapes."""
        return set()

    # ------------------------------------------------------------------ shared logic
    def layers(self) -> list[nn.Module]:
        return [layer for stage in self._stages() for layer in stage]

    def num_layers(self) -> int:
        return len(self.layers())

    def _locate(self) -> list[tuple[int, int]]:
        """Flat layer index -> (stage index, position inside the stage)."""
        return [(s, i) for s, stage in enumerate(self._stages()) for i in range(len(stage))]

    @contextmanager
    def mask_heads(
        self, heads: dict[int, list[int]], kind: str | None = None
    ) -> Iterator[None]:
        """Zero the output of the given heads, ``{layer: [head, ...]}``.

        This sets the head's attention output ``H_h`` to zero, so it no longer contributes
        to the layer output ``z`` (Eqs. 1-2 in the paper). The model is restored on exit.
        """
        with _ExitStack() as stack:
            for layer, layer_heads in heads.items():
                if layer_heads:
                    stack.enter(self._mask_layer_heads(layer, list(layer_heads), kind))
            yield

    @contextmanager
    def skip_layers(self, layers: list[int] | set[int]) -> Iterator[None]:
        """Run the model without the given layers (weights of the others are kept)."""
        layers = set(int(i) for i in layers)
        self._check_removable(layers)
        originals = list(self._stages())
        try:
            self._apply_removal(layers)
            yield
        finally:
            for s, stage in enumerate(originals):
                self._set_stage(s, stage)

    def prune_layers(self, layers: list[int] | set[int]) -> "VideoTransformer":
        """Return a copy of the model with the given layers removed for good."""
        layers = set(int(i) for i in layers)
        self._check_removable(layers)
        pruned = copy.deepcopy(self)
        pruned._apply_removal(layers)
        return pruned

    def _check_removable(self, layers: set[int]) -> None:
        n = self.num_layers()
        bad = [i for i in layers if not 0 <= i < n]
        if bad:
            raise IndexError(f"{self.name} has {n} layers, got indices {bad}")
        blocked = layers & self.protected_layers()
        if blocked:
            raise ValueError(
                f"Layers {sorted(blocked)} of {self.name} change the tensor shape "
                "and cannot be removed"
            )

    def _apply_removal(self, layers: set[int]) -> None:
        location = self._locate()
        stages = self._stages()
        for s, stage in enumerate(stages):
            keep = [
                module
                for i, module in enumerate(stage)
                if location.index((s, i)) not in layers
            ]
            container = nn.Sequential(*keep) if isinstance(stage, nn.Sequential) else nn.ModuleList(keep)
            self._set_stage(s, container)

    # ------------------------------------------------------------------ attention maps
    @contextmanager
    def record_attention(self, layers: list[int]) -> Iterator[dict]:
        """Record attention probabilities of the given layers during the next forward.

        Yields a dict ``{layer: {kind: tensor}}`` filled in by the forward pass.
        """
        raise NotImplementedError
        yield  # pragma: no cover

    def head_attention_maps(
        self, x: torch.Tensor, layer: int, kind: str | None = None
    ) -> torch.Tensor:
        """Attention received by every token, per head: ``(heads, T', H', W')`` for one video."""
        raise NotImplementedError


class _ExitStack:
    """Tiny ExitStack for context managers created in a loop."""

    def __init__(self) -> None:
        self._exits: list = []

    def enter(self, cm) -> None:
        cm.__enter__()
        self._exits.append(cm)

    def __enter__(self) -> "_ExitStack":
        return self

    def __exit__(self, *exc) -> bool:
        while self._exits:
            self._exits.pop().__exit__(None, None, None)
        return False


@contextmanager
def zero_input_channels(module: nn.Module, channel_slices: list[slice]) -> Iterator[None]:
    """Zero channels of a module's input (last dim) with a forward pre-hook."""

    def hook(_module, args):
        x = args[0].clone()
        for sl in channel_slices:
            x[..., sl] = 0
        return (x, *args[1:])

    handle = module.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def head_slices(heads: list[int], head_dim: int) -> list[slice]:
    return [slice(h * head_dim, (h + 1) * head_dim) for h in heads]
