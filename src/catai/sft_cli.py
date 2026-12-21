"""Command-line interface for CatAI supervised fine-tuning."""

from __future__ import annotations

import argparse
import math
import copy
import hashlib
import time

import torch
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Subset,
    WeightedRandomSampler,
    random_split,
)

from .chat_dataset import DEFAULT_STATE, PERSONALITY_SYSTEM_PROMPT, load_chat_dataset, state_system_message
from .checkpoint import (load_checkpoint, load_checkpoint_metadata, load_checkpoint_state, save_checkpoint)
from .device import resolve_device
from .model import CatAI
from .sft import IGNORE_INDEX, ChatSupervisedDataset, evaluate_sft, sft_train_step
from .training import create_adamw
from .integrity import sha256_files
from .tokenizer import BPETokenizer, CharTokenizer


def build_parser() -> argparse.ArgumentParser:
    """Build the supervised fine-tuning argument parser."""
    parser = argparse.ArgumentParser(description="Fine-tune a CatAI checkpoint on chat data.")
    parser.add_argument("--base-checkpoint", required=True, help="Pretrained CatAI checkpoint.")
    parser.add_argument("--dataset", required=True, help="Base chat dataset JSONL, such as OASST1.")
    parser.add_argument(
        "--personality-dataset",
        default=None,
        help="Optional curated CatAI dataset to upsample separately from the base chat data.",
    )
    parser.add_argument(
        "--personality-ratio",
        type=float,
        default=0.25,
        help="Target share of training samples drawn from --personality-dataset (0 < ratio < 1).",
    )
    parser.add_argument(
        "--emotion-dataset",
        default=None,
        help="Optional GoEmotions/DailyDialog/EmpatheticDialogues mixture in CatAI JSONL format.",
    )
    parser.add_argument(
        "--emotion-ratio",
        type=float,
        default=0.0,
        help="Target share of samples drawn from --emotion-dataset (0 < ratio < 1).",
    )
    parser.add_argument("--smol-smoltalk-dataset", default=None, help="Optional Apache-2.0 Smol-SmolTalk chat JSONL.")
    parser.add_argument("--smol-smoltalk-ratio", type=float, default=0.0, help="Target SFT share from --smol-smoltalk-dataset.")
    parser.add_argument("--blended-skill-talk-dataset", default=None, help="Optional CC-BY-4.0 Blended Skill Talk chat JSONL.")
    parser.add_argument("--blended-skill-talk-ratio", type=float, default=0.0, help="Target SFT share from --blended-skill-talk-dataset.")
    parser.add_argument("--ultrachat-dataset", default=None, help="Optional MIT-licensed UltraChat 200k sample JSONL.")
    parser.add_argument("--ultrachat-ratio", type=float, default=0.0, help="Target SFT share from --ultrachat-dataset.")
    parser.add_argument("--expanded-chat-dataset", default=None, help="Optional approved expanded chat JSONL, excluding the separately sampled UltraChat records.")
    parser.add_argument("--expanded-chat-ratio", type=float, default=0.0, help="Target SFT share from --expanded-chat-dataset.")
    parser.add_argument("--markdown-dataset", default=None, help="Optional CatAI-authored Markdown-formatting SFT JSONL.")
    parser.add_argument("--markdown-ratio", type=float, default=0.0, help="Target SFT share drawn from --markdown-dataset.")
    parser.add_argument("--gsm8k-dataset", default=None, help="Optional MIT-licensed GSM8K math instruction JSONL.")
    parser.add_argument("--gsm8k-ratio", type=float, default=0.0, help="Target SFT share from --gsm8k-dataset.")
    parser.add_argument("--minimum-tokens-per-parameter", type=float, default=0.0,
                        help="Reject a base checkpoint below this recorded pretraining token/parameter ratio.")
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
        help="Limit the number of weighted training examples sampled per epoch.",
    )
    parser.add_argument(
        "--max-validation-examples",
        type=int,
        default=None,
        help="Cap validation examples after splitting each source dataset.",
    )
    parser.add_argument("--checkpoint", default="catai-sft.pt", help="Fine-tuned checkpoint output path.")
    parser.add_argument("--resume-from", default=None, help="Resume model, optimizer, and data position from a recovery checkpoint.")
    parser.add_argument("--recovery-checkpoint", default=None, help="Separate checkpoint updated during training.")
    parser.add_argument("--checkpoint-every-batches", type=int, default=50, help="Save recovery state every N batches.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--validation-split", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto", help="Use BF16 autocast on supported CUDA GPUs; CPU remains FP32.")
    return parser


def _load_tokenizer(metadata: dict) -> CharTokenizer | BPETokenizer:
    tokenizer_type = metadata.get("type")
    vocabulary = metadata.get("vocabulary")
    if not isinstance(vocabulary, list):
        raise ValueError("checkpoint has invalid tokenizer vocabulary")

    if tokenizer_type == "char":
        return CharTokenizer(tuple(vocabulary))

    if tokenizer_type == "bpe":
        merges = metadata.get("merges", [])
        if not isinstance(merges, list):
            raise ValueError("checkpoint has invalid BPE merge metadata")
        try:
            normalized_merges = tuple(tuple(pair) for pair in merges)
        except TypeError as exc:
            raise ValueError("checkpoint has invalid BPE merge metadata") from exc
        return BPETokenizer(tuple(vocabulary), normalized_merges)

    raise ValueError("checkpoint has unsupported tokenizer metadata")


def main(argv: list[str] | None = None) -> int:
    """Fine-tune a pretrained CatAI model on supervised chat examples."""
    args = build_parser().parse_args(argv)
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.checkpoint_every_batches < 1:
        raise ValueError("--checkpoint-every-batches must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.grad_clip <= 0:
        raise ValueError("--grad-clip must be positive")
    if not 0.0 <= args.validation_split < 1.0:
        raise ValueError("--validation-split must be in [0, 1)")
    if args.patience is not None and args.patience < 1:
        raise ValueError("--patience must be positive")
    if args.sequence_length is not None and args.sequence_length < 1:
        raise ValueError("--sequence-length must be positive")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    if args.minimum_tokens_per_parameter < 0:
        raise ValueError("--minimum-tokens-per-parameter must be non-negative")
    if not 0.0 < args.personality_ratio < 1.0:
        raise ValueError("--personality-ratio must be greater than 0 and less than 1")
    if not 0.0 <= args.emotion_ratio < 1.0:
        raise ValueError("--emotion-ratio must be in [0, 1)")
    if args.emotion_dataset and args.emotion_ratio <= 0.0:
        raise ValueError("--emotion-ratio must be positive when --emotion-dataset is provided")
    if not args.emotion_dataset and args.emotion_ratio != 0.0:
        raise ValueError("--emotion-ratio requires --emotion-dataset")
    for dataset_path, ratio, label in (
        (args.smol_smoltalk_dataset, args.smol_smoltalk_ratio, "smol-smoltalk"),
        (args.blended_skill_talk_dataset, args.blended_skill_talk_ratio, "blended-skill-talk"),
        (args.ultrachat_dataset, args.ultrachat_ratio, "ultrachat"),
        (args.expanded_chat_dataset, args.expanded_chat_ratio, "expanded-chat"),
        (args.markdown_dataset, args.markdown_ratio, "markdown"),
        (args.gsm8k_dataset, args.gsm8k_ratio, "gsm8k"),
    ):
        if not 0.0 <= ratio < 1.0:
            raise ValueError(f"--{label}-ratio must be in [0, 1)")
        if dataset_path and ratio <= 0.0:
            raise ValueError(f"--{label}-ratio must be positive when its dataset is provided")
        if not dataset_path and ratio != 0.0:
            raise ValueError(f"--{label}-ratio requires its dataset")
    if args.samples_per_epoch is not None and args.samples_per_epoch < 1:
        raise ValueError("--samples-per-epoch must be positive")
    if args.max_validation_examples is not None and args.max_validation_examples < 1:
        raise ValueError("--max-validation-examples must be positive")

    metadata = load_checkpoint_metadata(args.base_checkpoint)
    model_metadata = metadata.get("model")
    tokenizer_metadata = metadata.get("tokenizer")
    if not isinstance(model_metadata, dict) or not isinstance(tokenizer_metadata, dict):
        raise ValueError("base checkpoint is missing model/tokenizer metadata")

    if args.minimum_tokens_per_parameter > 0:
        training_metadata = metadata.get("training")
        actual_tokens = (
            training_metadata.get("total_tokens")
            if isinstance(training_metadata, dict) else None
        )
        parameter_count = model_metadata.get("parameter_count")
        if not isinstance(actual_tokens, int) or not isinstance(parameter_count, int) or parameter_count < 1:
            raise ValueError(
                "base checkpoint lacks recorded training.total_tokens or model.parameter_count; "
                "retrain it with the current CatAI trainer before SFT"
            )
        if training_metadata.get("document_eos_version") != 1:
            raise ValueError(
                "base checkpoint was trained without explicit per-document EOS boundaries; "
                "run full pretraining with the current corpus format before SFT"
            )
        achieved_ratio = actual_tokens / parameter_count
        if achieved_ratio < args.minimum_tokens_per_parameter:
            raise ValueError(
                f"base checkpoint is undertrained: {actual_tokens:,} training tokens for "
                f"{parameter_count:,} parameters ({achieved_ratio:.1f} tokens/parameter); "
                f"at least {args.minimum_tokens_per_parameter:.1f} are required. "
                "Run full pretraining and use its new checkpoint instead of reusing this one."
            )
        print(
            f"Base checkpoint pretraining: {actual_tokens:,} tokens, "
            f"{parameter_count:,} parameters ({achieved_ratio:.1f} tokens/parameter).",
            flush=True,
        )

    tokenizer = _load_tokenizer(tokenizer_metadata)
    sequence_length = (
        args.sequence_length
        if args.sequence_length is not None
        else int(model_metadata["max_seq_len"])
    )

    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=sequence_length,
        d_model=int(model_metadata["d_model"]),
        n_heads=int(model_metadata["n_heads"]),
        n_layers=int(model_metadata["n_layers"]),
    )
    device = resolve_device(args.device)
    model.to(device)
    base_step = load_checkpoint(args.base_checkpoint, model, map_location=device)

    base_examples = load_chat_dataset(args.dataset)
    base_dataset = ChatSupervisedDataset(
        base_examples, tokenizer, sequence_length
    )
    print(
        f"base chat data: {len(base_examples)} loaded, "
        f"{base_dataset.compacted_examples} compacted to the latest turn, "
        f"{base_dataset.skipped_overlength_examples} overlength examples skipped, "
        f"{base_dataset.skipped_system_prompt_examples} with oversized system prompts",
        flush=True,
    )
    personality_dataset = None
    personality_examples_count = 0
    if args.personality_dataset:
        personality_examples = load_chat_dataset(args.personality_dataset)
        personality_examples_count = len(personality_examples)
        personality_dataset = ChatSupervisedDataset(
            personality_examples, tokenizer, sequence_length
        )
        print(
            f"CatAI instruction data: {personality_examples_count} loaded, "
            f"{personality_dataset.compacted_examples} compacted to the latest turn, "
            f"{personality_dataset.skipped_overlength_examples} overlength examples skipped, "
            f"{personality_dataset.skipped_system_prompt_examples} with oversized system prompts",
            flush=True,
        )

    emotion_dataset = None
    emotion_examples_count = 0
    if args.emotion_dataset:
        emotion_examples = load_chat_dataset(args.emotion_dataset)
        emotion_examples_count = len(emotion_examples)
        emotion_dataset = ChatSupervisedDataset(
            emotion_examples, tokenizer, sequence_length
        )
        print(
            f"Emotion-aware data: {emotion_examples_count} loaded, "
            f"{emotion_dataset.compacted_examples} compacted to the latest turn, "
            f"{emotion_dataset.skipped_overlength_examples} overlength examples skipped, "
            f"{emotion_dataset.skipped_system_prompt_examples} with oversized system prompts",
            flush=True,
        )

    smol_smoltalk_dataset = None
    smol_smoltalk_examples_count = 0
    if args.smol_smoltalk_dataset:
        smol_examples = load_chat_dataset(args.smol_smoltalk_dataset)
        smol_smoltalk_examples_count = len(smol_examples)
        smol_smoltalk_dataset = ChatSupervisedDataset(smol_examples, tokenizer, sequence_length)
        print(
            f"Smol-SmolTalk data: {smol_smoltalk_examples_count} loaded, "
            f"{smol_smoltalk_dataset.compacted_examples} compacted, "
            f"{smol_smoltalk_dataset.skipped_overlength_examples} skipped, "
            f"{smol_smoltalk_dataset.skipped_system_prompt_examples} with oversized system prompts",
            flush=True,
        )

    blended_skill_talk_dataset = None
    blended_skill_talk_examples_count = 0
    if args.blended_skill_talk_dataset:
        blended_examples = load_chat_dataset(args.blended_skill_talk_dataset)
        blended_skill_talk_examples_count = len(blended_examples)
        blended_skill_talk_dataset = ChatSupervisedDataset(blended_examples, tokenizer, sequence_length)
        print(
            f"Blended Skill Talk data: {blended_skill_talk_examples_count} loaded, "
            f"{blended_skill_talk_dataset.compacted_examples} compacted, "
            f"{blended_skill_talk_dataset.skipped_overlength_examples} skipped, "
            f"{blended_skill_talk_dataset.skipped_system_prompt_examples} with oversized system prompts",
            flush=True,
        )


    ultrachat_dataset = None
    ultrachat_examples_count = 0
    if args.ultrachat_dataset:
        ultrachat_examples = load_chat_dataset(args.ultrachat_dataset)
        ultrachat_examples_count = len(ultrachat_examples)
        ultrachat_dataset = ChatSupervisedDataset(ultrachat_examples, tokenizer, sequence_length)
        print(
            f"UltraChat 200k data: {ultrachat_examples_count} loaded, "
            f"{ultrachat_dataset.compacted_examples} compacted, "
            f"{ultrachat_dataset.skipped_overlength_examples} skipped",
            flush=True,
        )


    expanded_chat_dataset = None
    expanded_chat_examples_count = 0
    if args.expanded_chat_dataset:
        expanded_chat_examples = load_chat_dataset(args.expanded_chat_dataset)
        expanded_chat_examples_count = len(expanded_chat_examples)
        expanded_chat_dataset = ChatSupervisedDataset(
            expanded_chat_examples, tokenizer, sequence_length
        )
        print(
            f"Approved expanded chat data: {expanded_chat_examples_count} loaded, "
            f"{expanded_chat_dataset.compacted_examples} compacted, "
            f"{expanded_chat_dataset.skipped_overlength_examples} skipped",
            flush=True,
        )

    markdown_dataset = None
    markdown_examples_count = 0
    if args.markdown_dataset:
        markdown_examples = load_chat_dataset(args.markdown_dataset)
        markdown_examples_count = len(markdown_examples)
        markdown_dataset = ChatSupervisedDataset(
            markdown_examples, tokenizer, sequence_length
        )
        print(
            f"Markdown formatting data: {markdown_examples_count} loaded, "
            f"{markdown_dataset.compacted_examples} compacted, "
            f"{markdown_dataset.skipped_overlength_examples} skipped",
            flush=True,
        )

    gsm8k_dataset = None
    gsm8k_examples_count = 0
    if args.gsm8k_dataset:
        gsm8k_examples = load_chat_dataset(args.gsm8k_dataset)
        gsm8k_examples_count = len(gsm8k_examples)
        gsm8k_dataset = ChatSupervisedDataset(gsm8k_examples, tokenizer, sequence_length)
        print(
            f"GSM8K data: {gsm8k_examples_count} loaded, "
            f"{gsm8k_dataset.compacted_examples} compacted, "
            f"{gsm8k_dataset.skipped_overlength_examples} skipped",
            flush=True,
        )

    optional_ratio = math.fsum((
        args.personality_ratio if personality_dataset is not None else 0.0,
        args.emotion_ratio if emotion_dataset is not None else 0.0,
        args.smol_smoltalk_ratio if smol_smoltalk_dataset is not None else 0.0,
        args.blended_skill_talk_ratio if blended_skill_talk_dataset is not None else 0.0,
        args.ultrachat_ratio if ultrachat_dataset is not None else 0.0,
        args.expanded_chat_ratio if expanded_chat_dataset is not None else 0.0,
        args.markdown_ratio if markdown_dataset is not None else 0.0,
        args.gsm8k_ratio if gsm8k_dataset is not None else 0.0,
    ))
    if optional_ratio >= 1.0:
        raise ValueError("all optional SFT sampling ratios must add up to less than 1.0")

    # Normalize the residual decimal share (e.g. 1 - 0.6) so checkpoint
    # metadata and exact sampler configuration comparisons are deterministic.
    base_ratio = round(1.0 - optional_ratio, 12)
    source_specs: list[tuple[str, ChatSupervisedDataset, float]] = [
        ("base", base_dataset, base_ratio)
    ]
    if emotion_dataset is not None:
        source_specs.append(("emotion", emotion_dataset, args.emotion_ratio))
    if personality_dataset is not None:
        source_specs.append(("personality", personality_dataset, args.personality_ratio))
    if smol_smoltalk_dataset is not None:
        source_specs.append(("smol_smoltalk", smol_smoltalk_dataset, args.smol_smoltalk_ratio))
    if blended_skill_talk_dataset is not None:
        source_specs.append(("blended_skill_talk", blended_skill_talk_dataset, args.blended_skill_talk_ratio))
    if ultrachat_dataset is not None:
        source_specs.append(("ultrachat", ultrachat_dataset, args.ultrachat_ratio))
    if expanded_chat_dataset is not None:
        source_specs.append(("expanded_chat", expanded_chat_dataset, args.expanded_chat_ratio))
    if markdown_dataset is not None:
        source_specs.append(("markdown", markdown_dataset, args.markdown_ratio))
    if gsm8k_dataset is not None:
        source_specs.append(("gsm8k", gsm8k_dataset, args.gsm8k_ratio))

    # Remove exact serialized conversations duplicated across sources before
    # splitting any source into train/validation, preventing cross-source leakage.
    seen_examples: set[str] = set()
    unique_source_specs = []
    for source_name, source_dataset, source_ratio in source_specs:
        unique_indices = []
        for example_index in range(len(source_dataset)):
            sample = source_dataset[example_index]
            digest = hashlib.sha256(
                sample["input_ids"].contiguous().numpy().tobytes()
                + sample["labels"].contiguous().numpy().tobytes()
            ).hexdigest()
            if digest in seen_examples:
                continue
            seen_examples.add(digest)
            unique_indices.append(example_index)
        if unique_indices:
            unique_source_specs.append((
                source_name,
                Subset(source_dataset, unique_indices),
                source_ratio,
            ))
        else:
            print(
                f"WARNING: {source_name} contains only exact duplicates of earlier SFT sources; "
                "excluding it from this run.",
                flush=True,
            )
    if not unique_source_specs:
        raise ValueError("SFT sources contain no unique training examples")
    if len(unique_source_specs) != len(source_specs):
        ratio_total = math.fsum(ratio for _, _, ratio in unique_source_specs)
        source_specs = [
            (name, source_dataset, ratio / ratio_total)
            for name, source_dataset, ratio in unique_source_specs
        ]
    else:
        source_specs = unique_source_specs

    dataset_sizes = {name: len(source_dataset) for name, source_dataset, _ in source_specs}
    sampling_ratios = {name: ratio for name, _, ratio in source_specs}
    source_paths = [args.dataset] + [
        path for path in (
            args.personality_dataset, args.emotion_dataset,
            args.smol_smoltalk_dataset, args.blended_skill_talk_dataset,
            args.ultrachat_dataset, args.expanded_chat_dataset,
            args.markdown_dataset, args.gsm8k_dataset,
        ) if path
    ]
    resume_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "grad_clip": args.grad_clip,
        "validation_split": args.validation_split,
        "patience": args.patience,
        "sequence_length": sequence_length,
        "seed": args.seed,
        "precision": args.precision,
        "device": str(device),
        "samples_per_epoch": args.samples_per_epoch,
        "max_validation_examples": args.max_validation_examples,
        "sampling_ratios": sampling_ratios,
        "dataset_sizes": dataset_sizes,
        "base_checkpoint_sha256": sha256_files([args.base_checkpoint]),
        "dataset_sha256": sha256_files(source_paths),
        "personality_prompt_sha256": hashlib.sha256(
            PERSONALITY_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "default_system_message_sha256": hashlib.sha256(
            state_system_message(DEFAULT_STATE)["content"].encode("utf-8")
        ).hexdigest(),
    }
    dataset = (
        ConcatDataset([source_dataset for _, source_dataset, _ in source_specs])
        if len(source_specs) > 1
        else source_specs[0][1]
    )

    train_parts = []
    validation_parts = []
    weights: list[float] = []
    validation_weights: list[float] = []
    for source_index, (source_name, source_dataset, source_ratio) in enumerate(source_specs):
        if args.validation_split > 0.0:
            validation_size = max(1, int(len(source_dataset) * args.validation_split))
            train_size = len(source_dataset) - validation_size
            if train_size < 1:
                raise ValueError(
                    f"validation_split leaves no {source_name} training samples"
                )
            train_part, validation_part = random_split(
                source_dataset,
                [train_size, validation_size],
                generator=torch.Generator().manual_seed(args.seed + source_index),
            )
            validation_parts.append(validation_part)
            validation_weights.extend(
                [source_ratio / len(validation_part)] * len(validation_part)
            )
        else:
            train_part = source_dataset
        train_parts.append(train_part)
        weights.extend([source_ratio / len(train_part)] * len(train_part))

    train_dataset = (
        ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    )
    validation_dataset = None
    validation_loader = None
    if validation_parts:
        validation_dataset = (
            ConcatDataset(validation_parts)
            if len(validation_parts) > 1
            else validation_parts[0]
        )
        validation_sample_count = (
            args.max_validation_examples
            if args.max_validation_examples is not None
            else len(validation_dataset)
        )
        validation_sampler = WeightedRandomSampler(
            validation_weights,
            num_samples=validation_sample_count,
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed + 1000),
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            sampler=validation_sampler,
        )

    use_weighted_sampling = len(source_specs) > 1
    samples_per_epoch = args.samples_per_epoch or len(train_dataset)
    if not use_weighted_sampling:
        samples_per_epoch = min(samples_per_epoch, len(train_dataset))
    if use_weighted_sampling:
        sampler = WeightedRandomSampler(
            weights,
            num_samples=samples_per_epoch,
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    else:
        loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = create_adamw(model.parameters(), args.learning_rate, device)
    losses: list[float] = []
    validation_losses: list[float] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    best_optimizer_state = None
    stale_epochs = 0
    total_steps = 0
    resume_epoch_loss = 0.0
    resume_epoch_tokens = 0
    start_epoch = 0
    resume_batch = 0
    elapsed_before_run = 0.0
    saved_epoch_indices = None
    saved_next_batch_hash = None
    if args.resume_from:
        resume_metadata = load_checkpoint_metadata(args.resume_from)
        saved_resume_config = resume_metadata.get("resume_config")
        if resume_metadata.get("stage") != "sft-recovery":
            raise ValueError("resume checkpoint is not a CatAI SFT recovery checkpoint")
        if not isinstance(saved_resume_config, dict):
            raise ValueError("resume checkpoint is missing its SFT configuration fingerprint")
        saved_config_without_epochs = dict(saved_resume_config)
        current_config_without_epochs = dict(resume_config)
        saved_epochs = int(saved_config_without_epochs.pop("epochs", 0))
        current_epochs = int(current_config_without_epochs.pop("epochs", 0))
        if (
            saved_config_without_epochs != current_config_without_epochs
            or saved_epochs < 1
            or current_epochs < saved_epochs
        ):
            raise ValueError(
                "resume sanity check failed: SFT settings, base checkpoint, or dataset "
                "contents changed; only extending the planned epoch count is permitted"
            )
        resume_state = load_checkpoint_state(args.resume_from)
        restored_step = load_checkpoint(args.resume_from, model, optimizer, map_location=device)
        base_step = int(resume_state.get("base_step", 0))
        expected_step = base_step + int(resume_state.get("total_steps", 0))
        if restored_step != expected_step:
            raise ValueError(
                f"resume sanity check failed: checkpoint step {restored_step} "
                f"does not match saved training step {expected_step}"
            )
        if int(resume_state.get("samples_per_epoch", samples_per_epoch)) != samples_per_epoch:
            raise ValueError("resume sanity check failed: effective samples per epoch changed")
        start_epoch = int(resume_state.get("epoch_index", 0))
        resume_batch = int(resume_state.get("batch_index", 0))
        saved_epoch_indices = resume_state.get("epoch_indices")
        saved_next_batch_hash = resume_state.get("next_batch_hash")
        losses = list(resume_state.get("losses", []))
        validation_losses = list(resume_state.get("validation_losses", []))
        best_validation_loss = float(resume_state.get("best_validation_loss", float("inf")))
        best_epoch = int(resume_state.get("best_epoch", 0))
        best_model_state = resume_state.get("best_model_state")
        best_optimizer_state = resume_state.get("best_optimizer_state")
        stale_epochs = int(resume_state.get("stale_epochs", 0))
        total_steps = int(resume_state.get("total_steps", 0))
        elapsed_before_run = float(resume_state.get("elapsed_training_seconds", 0.0))
        if elapsed_before_run < 0:
            raise ValueError("resume sanity check failed: elapsed training time is negative")
        resume_epoch_loss = float(resume_state.get("current_epoch_loss", 0.0))
        resume_epoch_tokens = int(resume_state.get("current_epoch_tokens", 0))
        rng_state = resume_state.get("torch_rng_state")
        if rng_state is not None:
            torch.set_rng_state(rng_state)
        cuda_rng_state = resume_state.get("torch_cuda_rng_state_all")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng_state)
        print(
            f"Resuming at epoch {start_epoch + 1}, last completed batch {resume_batch}; "
            f"optimizer step {total_steps}.",
            flush=True,
        )
    total_batches = (samples_per_epoch + args.batch_size - 1) // args.batch_size
    progress_interval = max(1, total_batches // 10)
    started_at = time.perf_counter()

    def batch_hash(indices):
        if not indices:
            return None
        sample = train_dataset[indices[0]]["input_ids"][:10].detach().cpu().contiguous()
        return hashlib.sha256(sample.numpy().tobytes()).hexdigest()

    def save_recovery(epoch_index, batch_index, epoch_indices):
        if not args.recovery_checkpoint:
            return
        next_indices = (
            epoch_indices[batch_index * args.batch_size:(batch_index + 1) * args.batch_size]
            if epoch_index < args.epochs and batch_index * args.batch_size < len(epoch_indices)
            else []
        )
        next_hash = batch_hash(next_indices)
        extra = {
            "epoch_index": epoch_index,
            "batch_index": batch_index,
            "epoch_indices": epoch_indices if epoch_indices else None,
            "next_batch_hash": next_hash,
            "torch_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "losses": losses,
            "validation_losses": validation_losses,
            "best_validation_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "best_model_state": best_model_state,
            "best_optimizer_state": best_optimizer_state,
            "stale_epochs": stale_epochs,
            "total_steps": total_steps,
            "base_step": base_step,
            "current_epoch_loss": float(resume_epoch_loss.detach()) if isinstance(resume_epoch_loss, torch.Tensor) else resume_epoch_loss,
            "current_epoch_tokens": resume_epoch_tokens,
            "elapsed_training_seconds": elapsed_before_run + max(time.perf_counter() - started_at, 0.0),
            "batch_size": args.batch_size,
            "seed": args.seed,
            "sequence_length": sequence_length,
            "dataset_sizes": dataset_sizes,
            "sampling_ratios": sampling_ratios,
            "samples_per_epoch": samples_per_epoch,
        }
        save_checkpoint(
            args.recovery_checkpoint, model, optimizer, step=base_step + total_steps,
            epoch=epoch_index, loss=losses[-1] if losses else None,
            metadata={"stage": "sft-recovery", "model": sft_model_metadata_for_resume(),
                      "tokenizer": dict(tokenizer_metadata), "resume_config": resume_config},
            extra_state=extra,
        )

    def sft_model_metadata_for_resume():
        result = dict(model_metadata)
        result["max_seq_len"] = sequence_length
        return result

    for epoch in range(start_epoch, args.epochs):
        if saved_epoch_indices is not None and epoch == start_epoch:
            epoch_indices = list(saved_epoch_indices)
        elif use_weighted_sampling:
            generator = torch.Generator().manual_seed(args.seed + epoch)
            epoch_indices = torch.multinomial(
                torch.tensor(weights, dtype=torch.double),
                num_samples=samples_per_epoch,
                replacement=True,
                generator=generator,
            ).tolist()
        else:
            generator = torch.Generator().manual_seed(args.seed + epoch)
            epoch_indices = torch.randperm(
                len(train_dataset), generator=generator
            )[:samples_per_epoch].tolist()
        batches_for_epoch = [
            epoch_indices[i:i + args.batch_size]
            for i in range(0, len(epoch_indices), args.batch_size)
        ]
        if not batches_for_epoch:
            raise ValueError("training dataset produced no batches")
        total_loss = resume_epoch_loss if epoch == start_epoch else 0.0
        epoch_tokens = resume_epoch_tokens if epoch == start_epoch else 0
        first_batch = resume_batch if epoch == start_epoch else 0
        print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
        if first_batch and saved_next_batch_hash:
            actual_hash = batch_hash(batches_for_epoch[first_batch])
            print(
                f"resume sanity: last batch index {first_batch}; optimizer step {total_steps}; "
                f"lr={optimizer.param_groups[0]['lr']:.8g}; next-batch token hash {actual_hash}",
                flush=True,
            )
            if actual_hash != saved_next_batch_hash:
                raise ValueError("resume sanity check failed: next-batch token hash differs")
        elif epoch == start_epoch and args.resume_from:
            print(
                f"resume sanity: last batch index {first_batch}; optimizer step {total_steps}; "
                f"lr={optimizer.param_groups[0]['lr']:.8g}; "
                f"next-batch token hash {batch_hash(batches_for_epoch[first_batch]) if first_batch < len(batches_for_epoch) else 'epoch-boundary'}",
                flush=True,
            )
        for batch_offset in range(first_batch, len(batches_for_epoch)):
            indices = batches_for_epoch[batch_offset]
            batch = {
                "input_ids": torch.stack([train_dataset[i]["input_ids"] for i in indices]),
                "labels": torch.stack([train_dataset[i]["labels"] for i in indices]),
            }
            target_tokens = int(batch["labels"].ne(IGNORE_INDEX).sum().item())
            batch_input_ids = batch["input_ids"].to(device)
            batch_labels = batch["labels"].to(device)
            batch_loss = sft_train_step(
                model, optimizer, batch_input_ids, batch_labels, grad_clip=args.grad_clip,
                precision=args.precision, return_loss_tensor=True,
            )
            total_loss += batch_loss * target_tokens
            epoch_tokens += target_tokens
            total_steps += 1
            resume_epoch_loss = total_loss
            resume_epoch_tokens = epoch_tokens
            completed_batch = batch_offset + 1
            if completed_batch % args.checkpoint_every_batches == 0:
                save_recovery(epoch, completed_batch, epoch_indices)
            if completed_batch % progress_interval == 0 or completed_batch == len(batches_for_epoch):
                elapsed = max(time.perf_counter() - started_at, 1e-9)
                completed_total = epoch * total_batches + completed_batch
                remaining = max(0, args.epochs * total_batches - completed_total)
                eta = remaining * elapsed / max(completed_total - start_epoch * total_batches, 1)
                print(
                    f"  batch {completed_batch}/{len(batches_for_epoch)} "
                    f"loss={(float(total_loss.detach()) if isinstance(total_loss, torch.Tensor) else total_loss) / max(epoch_tokens, 1):.4f} ETA={eta:.0f}s",
                    flush=True,
                )
        if epoch_tokens == 0 and first_batch == 0:
            raise ValueError("training dataset produced no assistant target tokens")
        if epoch_tokens:
            epoch_loss = (float(total_loss.detach()) if isinstance(total_loss, torch.Tensor) else total_loss) / epoch_tokens
            if len(losses) < epoch + 1:
                losses.append(epoch_loss)
            else:
                losses[epoch] = epoch_loss
            print(f"epoch {epoch + 1}/{args.epochs}: train_loss={epoch_loss:.4f}", flush=True)
        if validation_loader is not None:
            validation_loss = evaluate_sft(model, validation_loader, device=device)
            if not math.isfinite(validation_loss):
                raise ValueError(f"SFT validation loss is not finite at epoch {epoch + 1}")
            if len(validation_losses) < epoch + 1:
                validation_losses.append(validation_loss)
            else:
                validation_losses[epoch] = validation_loss
            print(f"epoch {epoch + 1}/{args.epochs}: val_loss={validation_loss:.4f}", flush=True)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                best_model_state = copy.deepcopy(model.state_dict())
                best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if args.patience is not None and stale_epochs >= args.patience:
                    print(f"early stopping at epoch {epoch + 1}", flush=True)
                    resume_batch = 0
                    saved_epoch_indices = None
                    resume_epoch_loss = 0.0
                    resume_epoch_tokens = 0
                    save_recovery(epoch + 1, 0, [])
                    break
        resume_batch = 0
        saved_epoch_indices = None
        resume_epoch_loss = 0.0
        resume_epoch_tokens = 0
        save_recovery(epoch + 1, 0, [])


    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        if best_optimizer_state is not None:
            optimizer.load_state_dict(best_optimizer_state)
        print(
            f"restored best validation checkpoint from epoch {best_epoch}",
            flush=True,
        )

    elapsed = elapsed_before_run + max(time.perf_counter() - started_at, 1e-9)
    selected_epoch = best_epoch if best_epoch else len(losses)
    selected_loss = losses[selected_epoch - 1]
    sft_model_metadata = dict(model_metadata)
    sft_model_metadata["max_seq_len"] = sequence_length

    save_checkpoint(
        args.checkpoint,
        model,
        optimizer,
        step=base_step + total_steps,
        epoch=len(losses),
        loss=selected_loss,
        metadata={
            "stage": "sft",
            "base_checkpoint": str(args.base_checkpoint),
            "model": sft_model_metadata,
            "tokenizer": dict(tokenizer_metadata),
            "training": {
                "train_losses": losses,
                "validation_losses": validation_losses,
                "validation_split": args.validation_split,
                "validation_examples": (
                    len(validation_loader.sampler) if validation_loader is not None else 0
                ),
                "validation_sampling_ratios": (
                    sampling_ratios if validation_loader is not None else {}
                ),
                "validation_loss_unit": "per_assistant_token",
                "best_validation_loss": best_validation_loss if validation_loader is not None else None,
                "best_epoch": best_epoch if best_epoch else None,
                "selected_epoch": selected_epoch,
                "patience": args.patience,
                "seed": args.seed,
                "total_steps": total_steps,
                "examples": len(dataset),
                "base_examples": len(base_examples),
                "base_training_examples": len(base_dataset),
                "base_compacted_examples": base_dataset.compacted_examples,
                "base_skipped_overlength_examples": base_dataset.skipped_overlength_examples,
                "emotion_examples": emotion_examples_count,
                "emotion_training_examples": (
                    len(emotion_dataset) if emotion_dataset is not None else 0
                ),
                "emotion_compacted_examples": (
                    emotion_dataset.compacted_examples if emotion_dataset is not None else 0
                ),
                "emotion_skipped_overlength_examples": (
                    emotion_dataset.skipped_overlength_examples if emotion_dataset is not None else 0
                ),
                "emotion_ratio": (
                    args.emotion_ratio if emotion_dataset is not None else None
                ),
                "sampling_ratios": sampling_ratios,
                "samples_per_epoch": samples_per_epoch,
                "personality_examples": personality_examples_count,
                "personality_training_examples": (
                    len(personality_dataset) if personality_dataset is not None else 0
                ),
                "personality_compacted_examples": (
                    personality_dataset.compacted_examples
                    if personality_dataset is not None else 0
                ),
                "personality_skipped_overlength_examples": (
                    personality_dataset.skipped_overlength_examples
                    if personality_dataset is not None else 0
                ),
                "personality_ratio": (
                    args.personality_ratio
                    if personality_dataset is not None
                    else None
                ),
                "smol_smoltalk_examples": smol_smoltalk_examples_count,
                "smol_smoltalk_training_examples": (
                    len(smol_smoltalk_dataset) if smol_smoltalk_dataset is not None else 0
                ),
                "smol_smoltalk_ratio": (
                    args.smol_smoltalk_ratio if smol_smoltalk_dataset is not None else None
                ),
                "blended_skill_talk_examples": blended_skill_talk_examples_count,
                "blended_skill_talk_training_examples": (
                    len(blended_skill_talk_dataset) if blended_skill_talk_dataset is not None else 0
                ),
                "blended_skill_talk_ratio": (
                    args.blended_skill_talk_ratio if blended_skill_talk_dataset is not None else None
                ),
                "expanded_chat_examples": expanded_chat_examples_count,
                "expanded_chat_training_examples": (
                    len(expanded_chat_dataset) if expanded_chat_dataset is not None else 0
                ),
                "expanded_chat_ratio": (
                    args.expanded_chat_ratio if expanded_chat_dataset is not None else None
                ),
                "ultrachat_examples": ultrachat_examples_count,
                "ultrachat_training_examples": (
                    len(ultrachat_dataset) if ultrachat_dataset is not None else 0
                ),
                "ultrachat_ratio": (
                    args.ultrachat_ratio if ultrachat_dataset is not None else None
                ),
                "gsm8k_examples": gsm8k_examples_count,
                "gsm8k_training_examples": (
                    len(gsm8k_dataset) if gsm8k_dataset is not None else 0
                ),
                "gsm8k_ratio": (
                    args.gsm8k_ratio if gsm8k_dataset is not None else None
                ),
                "markdown_examples": markdown_examples_count,
                "markdown_training_examples": (
                    len(markdown_dataset) if markdown_dataset is not None else 0
                ),
                "markdown_ratio": (
                    args.markdown_ratio if markdown_dataset is not None else None
                ),
                "tokens_per_example": sequence_length,
                "seconds": elapsed,
            },
        },
    )
    print(f"fine-tuned {len(dataset)} chat examples in {elapsed:.1f}s")
    print(f"saved checkpoint to {args.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
