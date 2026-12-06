"""Video Swin Transformer, small (Liu et al., CVPR 2022), from torchvision."""

from __future__ import annotations

import types
from contextlib import contextmanager
from typing import Iterator
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import Swin3D_S_Weights, swin3d_s
from torchvision.models.video import swin_transformer as tv_swin

from .base import VideoTransformer


class VideoSwin(VideoTransformer):
    name = "videoswin"

    @classmethod
    def build(cls, num_classes: int, pretrained: bool = True) -> "VideoSwin":
        net = swin3d_s(weights=Swin3D_S_Weights.KINETICS400_V1 if pretrained else None)
        net.head = nn.Linear(net.head.in_features, num_classes)
        return cls(net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2))  # (B, T, C, H, W) -> (B, C, T, H, W)

    # layers -------------------------------------------------------------------------
    def _stage_indices(self) -> list[int]:
        return [
            i
            for i, module in enumerate(self.net.features)
            if isinstance(module, nn.Sequential)
        ]

    def _stages(self) -> list[nn.Module]:
        return [self.net.features[i] for i in self._stage_indices()]

    def _set_stage(self, index: int, container: nn.Module) -> None:
        self.net.features[self._stage_indices()[index]] = container

    def num_heads(self, layer: int) -> int:
        return self.layers()[layer].attn.num_heads

    @contextmanager
    def _mask_layer_heads(self, layer: int, heads: list[int], kind: str | None) -> Iterator[None]:
        # torchvision runs window attention as a function of the raw weights, so a hook on
        # `proj` would never fire. Zeroing the head's value rows gives H_h = A_h V_h = 0,
        # which is exactly the ablation in the paper.
        attn = self.layers()[layer].attn
        dim = attn.qkv.in_features
        head_dim = dim // attn.num_heads
        rows = torch.cat([torch.arange(2 * dim + h * head_dim, 2 * dim + (h + 1) * head_dim) for h in heads])
        saved_w = attn.qkv.weight.data[rows].clone()
        saved_b = attn.qkv.bias.data[rows].clone() if attn.qkv.bias is not None else None
        with torch.no_grad():
            attn.qkv.weight.data[rows] = 0
            if saved_b is not None:
                attn.qkv.bias.data[rows] = 0
        try:
            yield
        finally:
            with torch.no_grad():
                attn.qkv.weight.data[rows] = saved_w
                if saved_b is not None:
                    attn.qkv.bias.data[rows] = saved_b

    # attention maps -----------------------------------------------------------------
    @contextmanager
    def record_attention(self, layers: list[int]) -> Iterator[dict]:
        """Capture the softmax inside torchvision's window attention.

        The window attention calls ``F.softmax`` from the torchvision module, so we swap
        that module's ``F`` for a proxy while recording. Nothing global is changed.
        """
        records: dict = {layer: {} for layer in layers}
        modules = {self.layers()[layer].attn: layer for layer in layers}
        current: dict = {}

        def pre_hook(module, args):
            _, t, h, w, _ = args[0].shape
            window, shift = tv_swin._get_window_and_shift_size(
                list(module.shift_size), [t, h, w], list(module.window_size)
            )
            current.update(layer=modules[module], size=(t, h, w), window=window, shift=shift)

        def post_hook(module, args, output):
            current.clear()

        def softmax(x, *args, **kwargs):
            out = F.softmax(x, *args, **kwargs)
            if current:
                records[current["layer"]][None] = {
                    "attn": out.detach().cpu(),
                    "size": current["size"],
                    "window": current["window"],
                    "shift": current["shift"],
                }
            return out

        proxy = types.SimpleNamespace(**{n: getattr(F, n) for n in dir(F) if not n.startswith("__")})
        proxy.softmax = softmax
        handles = [m.register_forward_pre_hook(pre_hook) for m in modules]
        handles += [m.register_forward_hook(post_hook) for m in modules]
        try:
            with mock.patch.object(tv_swin, "F", proxy):
                yield records
        finally:
            for h in handles:
                h.remove()

    def head_attention_maps(self, x: torch.Tensor, layer: int, kind: str | None = None) -> torch.Tensor:
        """Attention each token receives inside its window, averaged over queries."""
        with torch.inference_mode(), self.record_attention([layer]) as rec:
            self(x[:1])
        r = rec[layer][None]
        attn, (t, h, w), window, shift = r["attn"], r["size"], r["window"], r["shift"]
        heads = attn.shape[1]
        pt, ph, pw = (-(-t // window[0]) * window[0], -(-h // window[1]) * window[1], -(-w // window[2]) * window[2])
        received = attn.mean(dim=2)  # (nW, heads, N): attention each key token receives
        received = received.reshape(
            pt // window[0], ph // window[1], pw // window[2], heads, window[0], window[1], window[2]
        )
        maps = received.permute(3, 0, 4, 1, 5, 2, 6).reshape(heads, pt, ph, pw)
        if sum(shift) > 0:  # undo the cyclic shift
            maps = torch.roll(maps, shifts=tuple(shift), dims=(1, 2, 3))
        return maps[:, :t, :h, :w]
