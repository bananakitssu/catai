"""Training utilities for causal language modeling."""

from __future__ import annotations

import math
from contextlib import nullcontext
from collections.abc import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader




def cosine_warmup_learning_rate(
    base_learning_rate: float,
    step: int,
    total_steps: int,
    *,
    warmup_fraction: float = 0.03,
    minimum_learning_rate_ratio: float = 0.1,
) -> float:
    """Return a deterministic linear-warmup/cosine-decay learning rate.

    step is zero-based and represents the update about to be performed.
    The schedule is derived from the full run length, so recovery jobs can
    resume it exactly without a separate scheduler state.
    """
    if base_learning_rate <= 0:
        raise ValueError("base_learning_rate must be positive")
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if not 0.0 <= minimum_learning_rate_ratio <= 1.0:
        raise ValueError("minimum_learning_rate_ratio must be in [0, 1]")

    if total_steps == 1:
        return float(base_learning_rate)

    warmup_steps = (
        max(1, int(total_steps * warmup_fraction))
        if warmup_fraction > 0.0 else 0
    )
    if warmup_steps and step < warmup_steps:
        return float(base_learning_rate * (step + 1) / warmup_steps)

    decay_steps = max(1, total_steps - warmup_steps)
    decay_index = max(0, step - warmup_steps)
    progress = min(1.0, decay_index / max(1, decay_steps - 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    multiplier = minimum_learning_rate_ratio + (
        1.0 - minimum_learning_rate_ratio
    ) * cosine
    return float(base_learning_rate * multiplier)


def make_next_token_batch(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split token sequences into inputs and one-token-shifted targets."""
    if tokens.ndim != 2 or tokens.size(1) < 2:
        raise ValueError("tokens must have shape (batch, sequence) with sequence >= 2")
    return tokens[:, :-1], tokens[:, 1:]


def causal_language_model_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy over next-token predictions."""
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("logits must be (batch, sequence, vocab) and targets must be (batch, sequence)")
    if logits.shape[:2] != targets.shape:
        raise ValueError("logits and targets sequence dimensions must match")
    return nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def clip_gradients(
    model: nn.Module,
    max_norm: float,
    *,
    return_tensor: bool = False,
) -> float | torch.Tensor:
    """Clip gradients and optionally keep the norm on-device to avoid a CUDA sync."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return norm if return_tensor else float(norm)


def create_adamw(
    parameters: Iterable[nn.Parameter],
    learning_rate: float,
    device: torch.device | str,
) -> torch.optim.Optimizer:
    """Create AdamW with fused CUDA updates when the installed backend supports them."""
    target = torch.device(device)
    parameter_list = list(parameters)
    if target.type == "cuda":
        try:
            return torch.optim.AdamW(parameter_list, lr=learning_rate, fused=True)
        except (TypeError, RuntimeError, NotImplementedError):
            pass
    return torch.optim.AdamW(parameter_list, lr=learning_rate)


def _autocast_context(device: torch.device, precision: str):
    """Resolve optional BF16 autocast without changing CPU training behavior."""
    if precision not in {"auto", "fp32", "bf16"}:
        raise ValueError("precision must be 'auto', 'fp32', or 'bf16'")
    if precision == "fp32" or device.type != "cuda":
        if precision == "bf16" and device.type != "cuda":
            raise ValueError("BF16 autocast requires a CUDA device")
        return nullcontext()
    supported = torch.cuda.is_bf16_supported()
    if precision == "bf16" and not supported:
        raise ValueError("this CUDA device does not support BF16")
    if precision == "auto" and not supported:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    grad_clip: float | None = None,
    *,
    precision: str = "auto",
    return_loss_tensor: bool = False,
) -> float | torch.Tensor:
    """Run one optimization step; optionally defer the device-to-host loss sync."""
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError("grad_clip must be positive when provided")
    model.train()
    inputs, targets = make_next_token_batch(tokens)
    device = next(model.parameters()).device
    with _autocast_context(device, precision):
        logits = model(inputs)
        loss = causal_language_model_loss(logits.float(), targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        clip_gradients(model, grad_clip, return_tensor=True)
    optimizer.step()
    detached_loss = loss.detach()
    return detached_loss if return_loss_tensor else float(detached_loss)


def evaluate(model: nn.Module, loader: DataLoader[torch.Tensor], device: torch.device | str = "cpu") -> float:
    """Evaluate mean next-token loss without updating model parameters."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for tokens in loader:
                inputs, targets = make_next_token_batch(tokens.to(device))
                loss = causal_language_model_loss(model(inputs), targets)
                target_count = targets.numel()
                total_loss += float(loss) * target_count
                total_tokens += target_count
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("loader must contain at least one target token")
    return total_loss / total_tokens


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    steps: int,
    grad_clip: float | None = None,
) -> list[float]:
    """Train on a fixed token batch for a number of optimization steps."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    return [train_step(model, optimizer, tokens, grad_clip=grad_clip) for _ in range(steps)]


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[torch.Tensor],
    grad_clip: float | None = None,
) -> float:
    """Train over every token window once and return the mean loss."""
    model.train()
    total_loss = 0.0
    total_tokens = 0
    for tokens in loader:
        batch_loss = train_step(model, optimizer, tokens, grad_clip=grad_clip)
        target_count = tokens.size(0) * (tokens.size(1) - 1)
        total_loss += batch_loss * target_count
        total_tokens += target_count
    if total_tokens == 0:
        raise ValueError("loader must contain at least one target token")
    return total_loss / total_tokens


def train_epochs(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[torch.Tensor],
    epochs: int,
    grad_clip: float | None = None,
) -> list[float]:
    """Train over a DataLoader for multiple epochs and return epoch losses."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    return [train_epoch(model, optimizer, loader, grad_clip=grad_clip) for _ in range(epochs)]
