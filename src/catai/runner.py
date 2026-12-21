"""High-level training runner for CatAI models."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .training import create_adamw, train_epochs


def run_training(
    model: nn.Module,
    loader: DataLoader[torch.Tensor],
    config: TrainingConfig,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    device: str | torch.device | None = None,
) -> list[float]:
    """Train a model using a shared configuration and return epoch losses."""
    target_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    model.to(target_device)

    if optimizer is None:
        optimizer = create_adamw(model.parameters(), config.learning_rate, target_device)

    return train_epochs(
        model,
        optimizer,
        loader,
        epochs=config.epochs,
        grad_clip=config.grad_clip,
    )
