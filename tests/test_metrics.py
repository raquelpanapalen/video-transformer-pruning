import pytest
import torch

from vtprune.importance import Scores, select_layers
from vtprune.metrics import delta_prob, jsd, relevance, topk_correct


def test_jsd_bounds_and_symmetry():
    p = torch.tensor([[0.7, 0.2, 0.1], [1.0, 0.0, 0.0]])
    q = torch.tensor([[0.1, 0.2, 0.7], [0.0, 1.0, 0.0]])
    assert torch.allclose(jsd(p, p), torch.zeros(2), atol=1e-6)
    assert torch.allclose(jsd(p, q), jsd(q, p))
    assert jsd(p, q)[1].item() == pytest.approx(1.0)  # disjoint support -> maximum
    assert ((jsd(p, q) >= 0) & (jsd(p, q) <= 1)).all()


def test_delta_prob_is_absolute():
    p = torch.tensor([[0.6, 0.4], [0.2, 0.8]])
    q = torch.tensor([[0.9, 0.1], [0.5, 0.5]])
    y = torch.tensor([0, 1])
    assert torch.allclose(delta_prob(p, q, y), torch.tensor([0.3, 0.3]))
    assert torch.allclose(relevance(torch.tensor([0.2]), torch.tensor([0.4])), torch.tensor([0.3]))


def test_topk_correct():
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.15, 0.05]])
    y = torch.tensor([1, 1])
    assert topk_correct(logits, y, 1) == 1
    assert topk_correct(logits, y, 2) == 2


def test_select_layers_skips_protected_and_orders():
    # layers 0..4 with layer 2 protected (not scored)
    scores = Scores(["L0", "L1", "L3", "L4"], torch.tensor([0.9, 0.1, 0.5, 0.3]),
                    torch.tensor([0.9, 0.1, 0.5, 0.3]), 10, {"layers": [0, 1, 3, 4]})
    assert select_layers(scores, 2, "low") == [1, 4]
    assert select_layers(scores, 2, "high") == [0, 3]
    with pytest.raises(ValueError):
        select_layers(scores, 5)
    assert Scores.from_dict(scores.to_dict()).units == scores.units
