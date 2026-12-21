"""Supervised fine-tuning utilities for CatAI chat models."""

from __future__ import annotations

from typing import Sequence
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.data import Dataset

from catai.chat_dataset import ALLOWED_ROLES, MULTI_AI_ROLES, is_assistant_output_role


IGNORE_INDEX = -100
ROLE_HEADER = "<|{role}|>\n"


def chat_token_stream(
    messages: Sequence[dict[str, str]],
    tokenizer: object,
) -> tuple[list[int], list[bool]]:
    """Encode a chat and mark tokens that belong to assistant responses."""
    if not messages:
        raise ValueError("messages must not be empty")

    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must provide an encode method")
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if any(message.get("role") in MULTI_AI_ROLES for message in messages):
        raise ValueError("SFT token streams must not contain other named AI assistants")

    token_ids: list[int] = []
    train_mask: list[bool] = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"unsupported message role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be a non-empty string")

        header_tokens = list(encode(ROLE_HEADER.format(role=role)))
        content_tokens = list(encode(content))
        newline_tokens = list(encode("\n"))

        token_ids.extend(header_tokens)
        train_mask.extend([False] * len(header_tokens))

        token_ids.extend(content_tokens)
        train_mask.extend([is_assistant_output_role(role)] * len(content_tokens))

        token_ids.extend(newline_tokens)
        train_mask.extend([is_assistant_output_role(role)] * len(newline_tokens))

        # End each generated assistant message explicitly. User/tool-result
        # messages are context, not responses, and must not receive EOS labels.
        if eos_token_id is not None and is_assistant_output_role(role):
            token_ids.append(int(eos_token_id))
            train_mask.append(True)

    if not token_ids:
        raise ValueError("chat messages must encode to at least one token")
    if not any(train_mask):
        raise ValueError("chat must contain assistant tokens")

    return token_ids, train_mask


class ChatSupervisedDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-length chat examples with loss masked to assistant responses."""

    def __init__(
        self,
        examples: Sequence[Sequence[dict[str, str]]],
        tokenizer: object,
        sequence_length: int,
    ) -> None:
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if not examples:
            raise ValueError("examples must not be empty")

        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        pad_token_id = int(eos_token_id) if eos_token_id is not None else 0
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            raise TypeError("tokenizer must provide an encode method")

        self.inputs: list[torch.Tensor] = []
        self.labels: list[torch.Tensor] = []
        self.compacted_examples = 0
        self.skipped_overlength_examples = 0
        self.skipped_system_prompt_examples = 0
        self.skipped_foreign_assistant_examples = 0

        for messages in examples:
            if any(message.get("role") in MULTI_AI_ROLES for message in messages):
                self.skipped_foreign_assistant_examples += 1
                continue
            parts: list[dict[str, object]] = []
            for message in messages:
                role = message.get("role")
                content = message.get("content")
                if role not in ALLOWED_ROLES:
                    raise ValueError(f"unsupported message role: {role!r}")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("message content must be a non-empty string")

                header_ids = list(encode(ROLE_HEADER.format(role=role)))
                content_ids = list(encode(content))
                newline_ids = list(encode("\n"))
                trainable = is_assistant_output_role(role)
                parts.append({
                    "role": role,
                    "input_ids": header_ids + content_ids + newline_ids,
                    "train_mask": (
                        [False] * len(header_ids)
                        + [trainable] * (len(content_ids) + len(newline_ids))
                    ),
                })
                if eos_token_id is not None and trainable:
                    parts[-1]["input_ids"].append(int(eos_token_id))
                    parts[-1]["train_mask"].append(True)

            target_length = sequence_length + 1
            original_length = sum(len(part["input_ids"]) for part in parts)

            if original_length > target_length:
                # Keep the state/tool system prompt and start at the latest user
                # turn. Dropping older turns as units avoids pairing an answer
                # with the wrong question after arbitrary token-tail truncation.
                system_count = 0
                while system_count < len(parts) and parts[system_count]["role"] == "system":
                    system_count += 1

                system_length = sum(
                    len(part["input_ids"]) for part in parts[:system_count]
                )
                if system_length > target_length:
                    # Keep the complete state/tool prompt or skip the whole
                    # example. One oversized system prompt must not abort SFT.
                    self.skipped_overlength_examples += 1
                    self.skipped_system_prompt_examples += 1
                    continue

                user_indices = [
                    index
                    for index in range(system_count, len(parts) - 1)
                    if parts[index]["role"] == "user"
                ]
                if not user_indices:
                    self.skipped_overlength_examples += 1
                    continue

                latest_user_index = user_indices[-1]
                parts = parts[:system_count] + parts[latest_user_index:]
                retained_length = sum(len(part["input_ids"]) for part in parts)
                if retained_length > target_length:
                    # Never teach from a partial question or answer. This one
                    # record is dropped rather than silently training fragments.
                    self.skipped_overlength_examples += 1
                    continue
                self.compacted_examples += 1

            token_ids = [
                token
                for part in parts
                for token in part["input_ids"]
            ]
            train_mask = [
                enabled
                for part in parts
                for enabled in part["train_mask"]
            ]

            if len(token_ids) < target_length:
                padding = target_length - len(token_ids)
                token_ids.extend([pad_token_id] * padding)
                train_mask.extend([False] * padding)

            inputs = torch.tensor(token_ids[:-1], dtype=torch.long)
            targets = torch.tensor(token_ids[1:], dtype=torch.long)
            target_mask = train_mask[1:]
            labels = targets.clone()
            labels[torch.tensor([not enabled for enabled in target_mask], dtype=torch.bool)] = IGNORE_INDEX

            if torch.all(labels == IGNORE_INDEX):
                raise ValueError("chat example contains no trainable assistant targets")

            self.inputs.append(inputs)
            self.labels.append(labels)

        if not self.inputs:
            raise ValueError(
                "no chat examples fit within sequence_length while preserving "
                "a complete latest user turn and assistant response"
            )

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError("dataset index out of range")
        return {"input_ids": self.inputs[index], "labels": self.labels[index]}


def supervised_causal_language_model_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Compute causal LM loss while ignoring non-assistant targets."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("logits must be (batch, sequence, vocab) and labels must be (batch, sequence)")
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels sequence dimensions must match")

    trainable = labels.ne(ignore_index)
    if not torch.any(trainable):
        raise ValueError("labels contain no trainable targets")

    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def sft_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    grad_clip: float | None = None,
    *,
    precision: str = "auto",
    return_loss_tensor: bool = False,
) -> float | torch.Tensor:
    """Run one SFT step with optional CUDA BF16 and deferred loss synchronization."""
    if input_ids.ndim != 2 or labels.ndim != 2:
        raise ValueError("input_ids and labels must have shape (batch, sequence)")
    if input_ids.shape != labels.shape:
        raise ValueError("input_ids and labels must have matching shapes")
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError("grad_clip must be positive when provided")

    model.train()
    device = next(model.parameters()).device
    if precision not in {"auto", "fp32", "bf16"}:
        raise ValueError("precision must be 'auto', 'fp32', or 'bf16'")
    if precision == "bf16" and device.type != "cuda":
        raise ValueError("BF16 autocast requires a CUDA device")
    use_bf16 = device.type == "cuda" and precision != "fp32" and torch.cuda.is_bf16_supported()
    if precision == "bf16" and not use_bf16:
        raise ValueError("this CUDA device does not support BF16")
    context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16 else nullcontext()
    )
    with context:
        logits = model(input_ids)
        loss = supervised_causal_language_model_loss(logits.float(), labels)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    detached_loss = loss.detach()
    return detached_loss if return_loss_tensor else float(detached_loss)


def evaluate_sft(
    model: nn.Module,
    loader: object,
    device: torch.device | str = "cpu",
) -> float:
    """Evaluate supervised loss without updating parameters."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_targets = 0
    try:
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                target_count = int(labels.ne(IGNORE_INDEX).sum().item())
                if target_count == 0:
                    continue
                batch_loss = supervised_causal_language_model_loss(
                    model(input_ids), labels
                )
                total_loss += float(batch_loss) * target_count
                total_targets += target_count
    finally:
        model.train(was_training)

    if total_targets == 0:
        raise ValueError("loader must contain at least one trainable assistant target")
    return total_loss / total_targets
