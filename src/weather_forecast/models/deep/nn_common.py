"""Shared torch utilities: tensor conversion, training loop, pinball loss."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(arr), dtype=torch.float32)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor,
                 quantiles: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss. ``pred``: (..., n_quantiles); ``target``: (...)."""
    err = target.unsqueeze(-1) - pred
    return torch.maximum(quantiles * err, (quantiles - 1) * err).mean()


def train_loop(
    model: nn.Module,
    loss_fn,
    dataset: torch.utils.data.TensorDataset,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    patience: int = 8,
) -> list[float]:
    """Small-scale full-batch-shuffled Adam loop with plateau early stopping.

    Returns per-epoch mean losses. Deterministic for a fixed seed.
    """
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    best, since_best = float("inf"), 0
    for _ in range(epochs):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model, *batch)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch[0])
            count += len(batch[0])
        epoch_loss = total / max(count, 1)
        history.append(epoch_loss)
        if epoch_loss < best - 1e-6:
            best, since_best = epoch_loss, 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    model.eval()
    return history
