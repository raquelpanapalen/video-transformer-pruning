"""Model wrapper tests on randomly initialised models (no downloads), CPU."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import TimesformerConfig, TimesformerForVideoClassification

from vtprune.complexity import count_parameters
from vtprune.importance import head_importance, layer_relevance
from vtprune.models import MViT, TimeSformer, VideoSwin, build_model

torch.manual_seed(0)
EXPECTED = {
    "timesformer": (12, [12] * 12, set()),
    "videoswin": (24, [3, 3, 6, 6] + [12] * 18 + [24, 24], set()),
    "mvit": (16, [1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8], {1, 3, 14}),
}


@pytest.fixture(scope="module", params=["timesformer", "videoswin", "mvit"])
def model(request):
    return build_model(request.param, num_classes=5, pretrained=False).eval()


@pytest.fixture(scope="module")
def clip():
    return torch.randn(1, 16, 3, 224, 224)


def run(model, x):
    with torch.inference_mode():
        return model(x)


def test_structure_matches_paper(model):
    layers, heads, protected = EXPECTED[model.name]
    assert model.num_layers() == layers
    assert [model.num_heads(i) for i in range(layers)] == heads
    assert model.protected_layers() == protected


def test_mask_heads_changes_output_and_restores(model, clip):
    base = run(model, clip)
    kind = model.head_kinds()[0]
    with model.mask_heads({model.num_layers() - 1: [0]}, kind=kind):
        masked = run(model, clip)
    assert not torch.allclose(base, masked)
    assert torch.equal(base, run(model, clip))


def test_skip_equals_prune_and_restores(model, clip):
    base = run(model, clip)
    removable = [i for i in range(model.num_layers()) if i not in model.protected_layers()]
    drop = removable[1:3]
    with model.skip_layers(drop):
        skipped = run(model, clip)
    assert torch.equal(base, run(model, clip))
    pruned = model.prune_layers(drop)
    assert pruned.num_layers() == model.num_layers() - 2
    assert count_parameters(pruned) < count_parameters(model)
    assert torch.allclose(run(pruned, clip), skipped, atol=1e-5)


def test_protected_layers_cannot_be_removed(model):
    for layer in model.protected_layers():
        with pytest.raises(ValueError):
            model.prune_layers([layer])
    with pytest.raises(IndexError):
        model.prune_layers([model.num_layers()])


def test_attention_maps(model, clip):
    base = run(model, clip)
    layer = model.num_layers() - 1
    with torch.inference_mode(), model.record_attention([layer]) as rec:
        out = model(clip)
    assert torch.equal(base, out), "recording must not change the output"
    record = rec[layer][model.head_kinds()[-1]]
    attn = record["attn"] if isinstance(record, dict) else record
    assert torch.allclose(attn.sum(-1), torch.ones(()), atol=1e-4), "softmax rows sum to 1"
    maps = model.head_attention_maps(clip, layer, kind=model.head_kinds()[-1])
    assert maps.shape[0] == model.num_heads(layer)
    assert maps.ndim == 4 and (maps >= 0).all()


def _replace_attention_output(model, layer):
    """Reference for 'all heads masked': the attention block outputs only its bias."""
    attn = model.layers()[layer].attn
    if isinstance(model, VideoSwin):
        return attn.register_forward_hook(lambda m, a, out: torch.zeros_like(out) + m.proj.bias)
    if isinstance(model, MViT):
        return attn.register_forward_hook(
            lambda m, a, out: (m.project(torch.zeros_like(out[0])), out[1])
        )
    raise TypeError


@pytest.mark.parametrize("name", ["videoswin", "mvit"])
def test_masking_all_heads_zeroes_attention(name, clip):
    model = build_model(name, num_classes=5, pretrained=False).eval()
    layer = 5
    with model.mask_heads({layer: list(range(model.num_heads(layer)))}):
        masked = run(model, clip)
    handle = _replace_attention_output(model, layer)
    expected = run(model, clip)
    handle.remove()
    assert torch.allclose(masked, expected, atol=1e-5)


def tiny_timesformer():
    config = TimesformerConfig(image_size=32, patch_size=16, num_frames=4, hidden_size=32,
                               num_hidden_layers=3, num_attention_heads=4, intermediate_size=64, num_labels=3)
    return TimeSformer(TimesformerForVideoClassification(config)).eval()


def test_importance_end_to_end():
    model = tiny_timesformer()
    data = TensorDataset(torch.randn(6, 4, 3, 32, 32), torch.tensor([0, 1, 2, 0, 1, 2]))
    loader = DataLoader(data, batch_size=4)

    layers = layer_relevance(model, loader)
    assert layers.num_samples == 6
    assert layers.meta["layers"] == [0, 1, 2]
    assert ((layers.relevance >= 0) & (layers.relevance <= 1)).all()

    heads = head_importance(model, loader, kind="spatial")
    assert len(heads.units) == 3 * 4
    with pytest.raises(ValueError):
        head_importance(model, loader)  # TimeSformer needs a kind
