import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from vtprune.train import evaluate, run_epoch


def test_accumulation_matches_large_batch():
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(8, 5), torch.randint(0, 3, (8,)))
    model = nn.Linear(5, 3)
    big, small = copy.deepcopy(model), copy.deepcopy(model)

    run_epoch(big, DataLoader(data, batch_size=8), "cpu", torch.optim.SGD(big.parameters(), lr=0.1))
    run_epoch(small, DataLoader(data, batch_size=2), "cpu", torch.optim.SGD(small.parameters(), lr=0.1), accumulate=4)

    for a, b in zip(big.parameters(), small.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_evaluate_reports_loss_and_accuracy():
    data = TensorDataset(torch.eye(3), torch.tensor([0, 1, 2]))
    model = nn.Identity()
    metrics = evaluate(model, DataLoader(data, batch_size=2), "cpu")
    assert metrics["top1"] == 100.0
    assert metrics["loss"] > 0
