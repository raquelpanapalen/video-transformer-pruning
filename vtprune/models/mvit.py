"""Multiscale Vision Transformer v2, small (Li et al., CVPR 2022), from torchvision."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s
from torchvision.models.video import mvit as tv_mvit

from .base import VideoTransformer, head_slices, zero_input_channels


class MViT(VideoTransformer):
    name = "mvit"

    @classmethod
    def build(cls, num_classes: int, pretrained: bool = True) -> "MViT":
        net = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None)
        linear = net.head[-1]
        net.head[-1] = nn.Linear(linear.in_features, num_classes)
        return cls(net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2))  # (B, T, C, H, W) -> (B, C, T, H, W)

    # layers -------------------------------------------------------------------------
    def _stages(self) -> list[nn.Module]:
        return [self.net.blocks]

    def _set_stage(self, index: int, container: nn.Module) -> None:
        self.net.blocks = container

    def num_heads(self, layer: int) -> int:
        return self.layers()[layer].attn.num_heads

    def protected_layers(self) -> set[int]:
        """Blocks that change channels or pool the skip path (the first block of a stage).

        For MViTv2-S these are layers {1, 3, 14}, as in the paper (Sec. 4.3).
        """
        return {
            i
            for i, block in enumerate(self.layers())
            if block.project is not None or block.pool_skip is not None
        }

    @contextmanager
    def _mask_layer_heads(self, layer: int, heads: list[int], kind: str | None) -> Iterator[None]:
        # Zero the head's slice right before the output projection. This also removes the
        # head's pooled-query residual, so the whole head output H_h is zero.
        attn = self.layers()[layer].attn
        with zero_input_channels(attn.project, head_slices(heads, attn.head_dim)):
            yield

    # attention maps -----------------------------------------------------------------
    @contextmanager
    def record_attention(self, layers: list[int]) -> Iterator[dict]:
        records: dict = {layer: {} for layer in layers}
        handles = []
        for layer in layers:
            attn_module = self.layers()[layer].attn

            def hook(module, args, _output, layer=layer):
                probs, q_thw, k_thw = _attention_probs(module, *args)
                records[layer][None] = {"attn": probs.detach().cpu(), "q_thw": q_thw, "k_thw": k_thw}

            handles.append(attn_module.register_forward_hook(hook))
        try:
            yield records
        finally:
            for h in handles:
                h.remove()

    def head_attention_maps(self, x: torch.Tensor, layer: int, kind: str | None = None) -> torch.Tensor:
        """Attention of the [CLS] token to every (pooled) key token."""
        with torch.inference_mode(), self.record_attention([layer]) as rec:
            self(x[:1])
        r = rec[layer][None]
        t, h, w = r["k_thw"]
        return r["attn"][0, :, 0, 1:].reshape(-1, t, h, w)


def _attention_probs(module: nn.Module, x: torch.Tensor, thw):
    """Recompute torchvision's MultiscaleAttention up to the softmax."""
    b, n, _ = x.shape
    q, k, _v = module.qkv(x).reshape(b, n, 3, module.num_heads, module.head_dim).transpose(1, 3).unbind(dim=2)
    k_thw = thw
    if module.pool_k is not None:
        k, k_thw = module.pool_k(k, thw)
    q_thw = thw
    if module.pool_q is not None:
        q, q_thw = module.pool_q(q, thw)
    attn = torch.matmul(module.scaler * q, k.transpose(2, 3))
    if module.rel_pos_h is not None:
        attn = tv_mvit._add_rel_pos(attn, q, q_thw, k_thw, module.rel_pos_h, module.rel_pos_w, module.rel_pos_t)
    return attn.softmax(dim=-1), q_thw, k_thw
