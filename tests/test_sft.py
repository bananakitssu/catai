import pytest

import torch

from catai.chat_dataset import ASSISTANT_OUTPUT_ROLES, DEFAULT_STATE, state_system_message
from catai.model import CatAI
from catai.sft import (
    IGNORE_INDEX,
    ChatSupervisedDataset,
    chat_token_stream,
    evaluate_sft,
    supervised_causal_language_model_loss,
    sft_train_step,
)
from catai.tokenizer import CharTokenizer


def test_sft_trains_eos_after_assistant_response():
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]

    tokens, train_mask = chat_token_stream(messages, tokenizer)
    assert tokens[-1] == tokenizer.eos_token_id
    assert train_mask[-1] is True

    dataset = ChatSupervisedDataset([messages], tokenizer, sequence_length=64)
    sample = dataset[0]
    assert tokenizer.eos_token_id in sample["labels"].tolist()


def test_sft_adds_eos_after_each_assistant_message():
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Follow-up question"},
        {"role": "assistant", "content": "Second answer"},
    ]

    tokens, train_mask = chat_token_stream(messages, tokenizer)
    eos_positions = [
        index for index, token in enumerate(tokens)
        if token == tokenizer.eos_token_id
    ]
    assert len(eos_positions) == 2
    assert all(train_mask[index] for index in eos_positions)

    dataset = ChatSupervisedDataset([messages], tokenizer, sequence_length=128)
    sample = dataset[0]
    assert int((sample["labels"] == tokenizer.eos_token_id).sum().item()) == 2


def test_chat_token_stream_masks_non_assistant_tokens():
    tokenizer = CharTokenizer.default()
    tokens, mask = chat_token_stream(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ],
        tokenizer,
    )

    assert len(tokens) == len(mask)
    assert any(mask)
    assert all(not enabled for enabled in mask[:10])


@pytest.mark.parametrize("role", ["assistant", "tool_call:assistant", "mcp_tool_call:assistant"])
def test_chat_token_stream_trains_native_assistant_roles(role):
    tokenizer = CharTokenizer.default()
    tokens, mask = chat_token_stream(
        [
            {"role": "user", "content": "Hello"},
            {"role": role, "content": "generated output"},
        ],
        tokenizer,
    )

    assert len(tokens) == len(mask)
    assert any(mask)
    user_prefix = tokenizer.encode("<|user|>\nHello\n")
    assert all(not enabled for enabled in mask[: len(user_prefix)])


def test_chat_dataset_returns_fixed_length_masked_labels():
    tokenizer = CharTokenizer.default()
    dataset = ChatSupervisedDataset(
        [
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        ],
        tokenizer,
        sequence_length=40,
    )

    sample = dataset[0]
    assert sample["input_ids"].shape == (40,)
    assert sample["labels"].shape == (40,)
    assert torch.any(sample["labels"] != IGNORE_INDEX)
    assert torch.any(sample["labels"] == IGNORE_INDEX)


def test_sft_loss_is_differentiable_with_ignored_targets():
    logits = torch.randn(2, 4, 8, requires_grad=True)
    labels = torch.tensor(
        [[IGNORE_INDEX, 2, 3, IGNORE_INDEX], [1, IGNORE_INDEX, 4, 5]]
    )

    loss = supervised_causal_language_model_loss(logits, labels)
    assert loss.ndim == 0
    loss.backward()
    assert logits.grad is not None


def test_sft_train_step_updates_parameters():
    torch.manual_seed(0)
    tokenizer = CharTokenizer.default()
    dataset = ChatSupervisedDataset(
        [
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ]
        ],
        tokenizer,
        sequence_length=40,
    )
    sample = dataset[0]

    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=40,
        d_model=16,
        n_heads=4,
        n_layers=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    sft_train_step(
        model,
        optimizer,
        sample["input_ids"].unsqueeze(0),
        sample["labels"].unsqueeze(0),
    )

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )


def test_chat_dataset_skips_oversized_system_prompt_without_aborting_sft():
    tokenizer = CharTokenizer.default()
    dataset = ChatSupervisedDataset(
        [
            [
                {"role": "system", "content": "RULES " * 40},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ],
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ],
        ],
        tokenizer,
        sequence_length=64,
    )

    assert len(dataset) == 1
    assert dataset.skipped_overlength_examples == 1
    assert dataset.skipped_system_prompt_examples == 1


def test_chat_dataset_drops_old_turns_without_splitting_latest_question_and_answer():
    tokenizer = CharTokenizer.default()
    dataset = ChatSupervisedDataset(
        [
            [
                {"role": "system", "content": "RULES"},
                {"role": "user", "content": "What was the old question?"},
                {"role": "assistant", "content": "This was the old answer."},
                {"role": "user", "content": "Explain recursion in one sentence."},
                {"role": "assistant", "content": "Recursion is when a function calls itself."},
            ]
        ],
        tokenizer,
        sequence_length=128,
    )

    sample = dataset[0]
    decoded = tokenizer.decode(sample["input_ids"].tolist())
    assert dataset.compacted_examples == 1
    assert dataset.skipped_overlength_examples == 0
    assert "RULES" in decoded
    assert "What was the old question?" not in decoded
    assert "Explain recursion in one sentence." in decoded
    assert "Recursion is when a function calls itself." in decoded
    assert torch.any(sample["labels"] != IGNORE_INDEX)


def test_chat_dataset_skips_a_latest_turn_that_cannot_fit_whole():
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "user", "content": "Question " + "extra details " * 80},
        {"role": "assistant", "content": "The answer starts here and cannot be fitted whole."},
    ]
    with pytest.raises(ValueError, match="no chat examples fit"):
        ChatSupervisedDataset([messages], tokenizer, sequence_length=64)


def test_chat_dataset_loads_and_validates_structured_state(tmp_path):
    from catai.chat_dataset import load_chat_dataset

    state = {
        "emotions": {
            "happiness": 0.7, "sadness": 0.1, "affection": 0.9,
            "curiosity": 0.8, "excitement": 0.6, "frustration": 0.1,
            "anger": 0.0, "fear": 0.0, "calmness": 0.5,
            "confidence": 0.8, "loneliness": 0.1, "playfulness": 0.9,
        },
        "needs": {
            "social_connection": 0.8, "stimulation": 0.7,
            "task_completion": 0.6, "rest": 0.2,
        },
        "personality": {
            "playful": 0.9, "curious": 0.85, "helpful": 0.8,
            "affectionate": 0.9, "seriousness": 0.3,
        },
    }
    import json

    path = tmp_path / "state.jsonl"
    path.write_text(
        json.dumps({
            "state": state,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hiii! :3"},
            ],
        }) + "\n",
        encoding="utf-8",
    )

    examples = load_chat_dataset(path)
    assert examples[0][0]["role"] == "system"
    from catai.chat_dataset import PERSONALITY_SYSTEM_PROMPT
    assert examples[0][0]["content"].startswith(PERSONALITY_SYSTEM_PROMPT)
    assert "CatAI internal state:" in examples[0][0]["content"]
    assert '"happiness":0.7' in examples[0][0]["content"]


def test_chat_dataset_rejects_out_of_range_state(tmp_path):
    from catai.chat_dataset import load_chat_dataset

    state = {
        "emotions": {
            "happiness": 1.2, "sadness": 0.1, "affection": 0.9,
            "curiosity": 0.8, "excitement": 0.6, "frustration": 0.1,
            "anger": 0.0, "fear": 0.0, "calmness": 0.5,
            "confidence": 0.8, "loneliness": 0.1, "playfulness": 0.9,
        },
        "needs": {
            "social_connection": 0.8, "stimulation": 0.7,
            "task_completion": 0.6, "rest": 0.2,
        },
        "personality": {
            "playful": 0.9, "curious": 0.85, "helpful": 0.8,
            "affectionate": 0.9, "seriousness": 0.3,
        },
    }
    import json

    path = tmp_path / "bad-state.jsonl"
    path.write_text(
        json.dumps({
            "state": state,
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ],
        }) + "\n",
        encoding="utf-8",
    )

    import pytest
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_chat_dataset(path)



def test_chat_dataset_requires_state(tmp_path):
    from catai.chat_dataset import load_chat_dataset

    import json

    path = tmp_path / "missing-state.jsonl"
    path.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ],
        }) + "\n",
        encoding="utf-8",
    )

    import pytest
    with pytest.raises(ValueError, match="missing required state"):
        load_chat_dataset(path)


def test_chat_dataset_preserves_state_system_prompt_when_truncated():
    tokenizer = CharTokenizer.default()
    messages = [
        state_system_message(DEFAULT_STATE),
        {"role": "user", "content": "Old question. " * 100},
        {"role": "assistant", "content": "Old answer. " * 100},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hiii! :3"},
    ]
    dataset = ChatSupervisedDataset(
        [messages],
        tokenizer,
        sequence_length=768,
    )

    assert dataset.compacted_examples == 1
    sample = dataset[0]
    expected_prefix = tokenizer.encode(
        "<|system|>\n" + state_system_message(DEFAULT_STATE)["content"] + "\n"
    )
    assert sample["input_ids"][: len(expected_prefix)].tolist() == expected_prefix
    assert torch.any(sample["labels"] != IGNORE_INDEX)


def test_recursion_instruction_keeps_next_token_labels_aligned():
    from catai.chat_dataset import load_chat_dataset

    tokenizer = CharTokenizer.default()
    examples = load_chat_dataset("data/instruction_chat.jsonl")
    example = next(
        item for item in examples
        if any(
            message["role"] == "user"
            and message["content"] == "Explain recursion in one sentence."
            for message in item
        )
    )
    tokens, train_mask = chat_token_stream(example, tokenizer)
    sequence_length = 1024
    assert len(tokens) <= sequence_length + 1

    dataset = ChatSupervisedDataset(
        [example], tokenizer, sequence_length=sequence_length
    )
    sample = dataset[0]
    decoded = tokenizer.decode(sample["input_ids"].tolist())
    assert "Explain recursion in one sentence." in decoded
    assert (
        "Recursion is when a function solves a problem by calling itself "
        "on a smaller version of that problem."
    ) in decoded

    for position in range(sequence_length):
        target_index = position + 1
        expected = (
            tokens[target_index]
            if target_index < len(tokens) and train_mask[target_index]
            else IGNORE_INDEX
        )
        assert sample["labels"][position].item() == expected


def test_sft_validation_loss_is_weighted_by_assistant_target_tokens(monkeypatch):
    from torch import nn
    from torch.utils.data import DataLoader

    class MarkerModel(nn.Module):
        def forward(self, input_ids):
            marker = input_ids[:, 0].float().view(-1, 1, 1)
            return marker.expand(-1, input_ids.shape[1], 2)

    def fake_loss(logits, labels):
        return logits[0, 0, 0]

    monkeypatch.setattr(
        "catai.sft.supervised_causal_language_model_loss",
        fake_loss,
    )
    loader = DataLoader([
        {
            "input_ids": torch.tensor([2, 0, 0, 0]),
            "labels": torch.tensor([1, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]),
        },
        {
            "input_ids": torch.tensor([4, 0, 0, 0]),
            "labels": torch.tensor([1, 1, 1, IGNORE_INDEX]),
        },
    ], batch_size=1)

    loss = evaluate_sft(MarkerModel(), loader)
    assert loss == pytest.approx(3.5)



def test_sft_train_step_can_return_detached_loss_tensor():
    tokenizer = CharTokenizer.default()
    dataset = ChatSupervisedDataset(
        [[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]],
        tokenizer,
        sequence_length=40,
    )
    sample = dataset[0]
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=40,
        d_model=16,
        n_heads=4,
        n_layers=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = sft_train_step(
        model,
        optimizer,
        sample["input_ids"].unsqueeze(0),
        sample["labels"].unsqueeze(0),
        return_loss_tensor=True,
    )
    assert isinstance(loss, torch.Tensor)
    assert not loss.requires_grad
    assert loss.item() > 0


def test_sft_dataset_excludes_foreign_named_assistant_transcripts():
    from catai.sft import ChatSupervisedDataset
    from catai.tokenizer import CharTokenizer

    examples = [
        [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "Hello."},
            {"role": "assistant:Gemini", "content": "I am Gemini."},
            {"role": "assistant", "content": "I am CatAI."},
        ],
        [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
        ],
    ]

    dataset = ChatSupervisedDataset(
        examples, CharTokenizer.default(), sequence_length=128
    )

    assert len(dataset) == 1
    assert dataset.skipped_foreign_assistant_examples == 1


@pytest.mark.parametrize(
    "role",
    ["assistant:Gemini", "assistant:Claude", "assistant:ChatGPT", "assistant:Qwen", "assistant:DeepSeek"],
)
def test_sft_token_stream_rejects_foreign_named_assistants(role):
    import pytest

    from catai.sft import chat_token_stream
    from catai.tokenizer import CharTokenizer

    with pytest.raises(ValueError, match="other named AI assistants"):
        chat_token_stream([
            {"role": "user", "content": "Hello."},
            {"role": role, "content": "Foreign model output."},
        ], CharTokenizer.default())
