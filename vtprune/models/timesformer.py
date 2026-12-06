"""TimeSformer (Bertasius et al., ICML 2021) from Hugging Face, divided space-time attention."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import TimesformerConfig, TimesformerForVideoClassification

from .base import VideoTransformer, head_slices, zero_input_channels

PRETRAINED = "facebook/timesformer-base-finetuned-k400"


class TimeSformer(VideoTransformer):
    name = "timesformer"

    def __init__(self, net: TimesformerForVideoClassification) -> None:
        super().__init__(net)
        if net.config.attention_type != "divided_space_time":
            raise ValueError("Only divided space-time attention is supported")

    @classmethod
    def build(cls, num_classes: int, num_frames: int = 16, pretrained: bool = True) -> "TimeSformer":
        if pretrained:
            net = TimesformerForVideoClassification.from_pretrained(
                PRETRAINED,
                num_frames=num_frames,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,  # new classifier head and time embeddings
            )
        else:
            config = TimesformerConfig(num_frames=num_frames, num_labels=num_classes)
            net = TimesformerForVideoClassification(config)
        return cls(net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(pixel_values=x).logits

    # layers -------------------------------------------------------------------------
    def _stages(self) -> list[nn.Module]:
        return [self.net.timesformer.encoder.layer]

    def _set_stage(self, index: int, container: nn.Module) -> None:
        self.net.timesformer.encoder.layer = container

    def num_heads(self, layer: int) -> int:
        return self.net.config.num_attention_heads

    def head_kinds(self) -> list[str | None]:
        return ["temporal", "spatial"]

    def _attention(self, layer: int, kind: str | None) -> nn.Module:
        block = self.layers()[layer]
        if kind == "temporal":
            return block.temporal_attention
        if kind == "spatial":
            return block.attention
        raise ValueError("TimeSformer heads need kind='temporal' or kind='spatial'")

    @contextmanager
    def _mask_layer_heads(self, layer: int, heads: list[int], kind: str | None) -> Iterator[None]:
        kinds = self.head_kinds() if kind is None else [kind]
        head_dim = self.net.config.hidden_size // self.num_heads(layer)
        with _all(zero_input_channels(self._attention(layer, k).output.dense, head_slices(heads, head_dim)) for k in kinds):
            yield

    # attention maps -----------------------------------------------------------------
    @contextmanager
    def record_attention(self, layers: list[int]) -> Iterator[dict]:
        records: dict = {layer: {} for layer in layers}
        handles = []
        for layer in layers:
            for kind in self.head_kinds():
                self_attn = self._attention(layer, kind).attention

                def hook(module, args, _output, layer=layer, kind=kind):
                    records[layer][kind] = _self_attention_probs(module, args[0]).detach().cpu()

                handles.append(self_attn.register_forward_hook(hook))
        try:
            yield records
        finally:
            for h in handles:
                h.remove()

    def head_attention_maps(self, x: torch.Tensor, layer: int, kind: str | None = "spatial") -> torch.Tensor:
        """Spatial: attention of the [CLS] token to each patch, per frame.
        Temporal: attention each frame receives, averaged over queries."""
        if kind not in ("spatial", "temporal"):
            raise ValueError("kind must be 'spatial' or 'temporal'")
        cfg = self.net.config
        t = x.shape[1]
        side = cfg.image_size // cfg.patch_size
        with torch.inference_mode(), self.record_attention([layer]) as rec:
            self(x[:1])
        attn = rec[layer][kind]
        if kind == "spatial":  # (T, heads, 1 + HW, 1 + HW)
            maps = attn[:, :, 0, 1:]  # (T, heads, HW)
            return maps.permute(1, 0, 2).reshape(-1, t, side, side)
        # temporal: (HW, heads, T, T) -> attention received by each frame
        maps = attn.mean(dim=2)  # (HW, heads, T)
        return maps.permute(1, 2, 0).reshape(-1, t, side, side)


def _self_attention_probs(module: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    b, n, c = hidden.shape
    qkv = module.qkv(hidden).reshape(b, n, 3, module.num_heads, c // module.num_heads).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    return F.softmax((q @ k.transpose(-2, -1)) * module.scale, dim=-1)


@contextmanager
def _all(cms) -> Iterator[None]:
    cms = list(cms)
    for cm in cms:
        cm.__enter__()
    try:
        yield
    finally:
        for cm in reversed(cms):
            cm.__exit__(None, None, None)
