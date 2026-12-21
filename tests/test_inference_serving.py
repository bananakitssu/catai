from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "scripts"))

from catai.checkpoint import save_checkpoint
from catai.model import CatAI
from catai.tokenizer import BPETokenizer, CharTokenizer, EOS_TOKEN
from export_inference import export_checkpoint
import runtime as inference_runtime
import context_engine
import pytest


@pytest.mark.parametrize(
    ("configured_endpoint", "expected_endpoint"),
    [
        ("s3.us-east-005.backblazeb2.com", "https://s3.us-east-005.backblazeb2.com"),
        ("https://s3.us-east-005.backblazeb2.com/", "https://s3.us-east-005.backblazeb2.com"),
        ('"s3.us-east-005.backblazeb2.com"', "https://s3.us-east-005.backblazeb2.com"),
        ("'https://s3.us-east-005.backblazeb2.com/'", "https://s3.us-east-005.backblazeb2.com"),
    ],
)
def test_b2_client_normalizes_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    configured_endpoint: str,
    expected_endpoint: str,
) -> None:
    monkeypatch.setenv("B2_ENDPOINT_URL", configured_endpoint)
    monkeypatch.setenv("B2_REGION", "us-east-005")
    monkeypatch.setenv("B2_KEY_ID", "test-key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "test-application-key")
    captured: dict[str, object] = {}

    def fake_client(service: str, **kwargs: object) -> object:
        captured["service"] = service
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(inference_runtime.boto3, "client", fake_client)

    inference_runtime._b2_client()

    assert captured["service"] == "s3"
    assert captured["endpoint_url"] == expected_endpoint
    assert captured["region_name"] == "us-east-005"


def _metadata(model: CatAI) -> dict:
    tokenizer = CharTokenizer.default()
    return {
        "model": {
            "max_seq_len": model.context_length,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
        },
        "tokenizer": {
            "type": "char",
            "vocabulary": list(tokenizer.vocabulary),
        },
    }


def test_exporter_strips_optimizer_state_and_writes_safe_bundle(tmp_path: Path) -> None:
    tokenizer = CharTokenizer.default()
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=12,
        d_model=16,
        n_heads=4,
        n_layers=2,
    )
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = tmp_path / "training.pt"
    output = tmp_path / "inference.npz"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        step=7,
        metadata=_metadata(model),
    )

    export_checkpoint(checkpoint, output)

    with np.load(output, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["__metadata__"].item()))
        assert metadata["format"] == "catai-numpy-inference"
        assert metadata["step"] == 7
        assert metadata["model"]["max_seq_len"] == 12
        assert "optimizer_state_dict" not in archive.files
        assert "token_embedding.weight" in archive.files
        # Input/output embeddings are tied in CatAI; the exporter omits the duplicate.
        assert "lm_head.weight" not in archive.files


def test_numpy_forward_matches_pytorch_reference() -> None:
    torch.manual_seed(4)
    tokenizer = CharTokenizer.default()
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=16,
        d_model=16,
        n_heads=4,
        n_layers=2,
    ).eval()
    weights = {
        name: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, value in model.state_dict().items()
    }
    tokens = [4, 18, 31, 42, 8, 2]
    with torch.no_grad():
        expected = model(torch.tensor([tokens], dtype=torch.long))[0, -1].cpu().numpy()

    actual = inference_runtime._forward(
        weights,
        {
            "max_seq_len": 16,
            "d_model": 16,
            "n_heads": 4,
            "n_layers": 2,
        },
        tokens,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)


def test_cached_forward_matches_sliding_window_reference_without_recomputing_prefix() -> None:
    torch.manual_seed(12)
    tokenizer = CharTokenizer.default()
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=8,
        d_model=16,
        n_heads=4,
        n_layers=2,
    ).eval()
    weights = {
        name: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, value in model.state_dict().items()
    }
    metadata = {
        "max_seq_len": 8,
        "d_model": 16,
        "n_heads": 4,
        "n_layers": 2,
    }
    tokens = [4, 18, 31, 42, 8, 2, 17, 23, 11, 9, 15, 6]
    cached_logits, cache = inference_runtime._forward_cached(
        weights, metadata, tokens[:8]
    )
    rotary_frequencies = metadata["_rotary_inv_freq"]

    for token in tokens[8:]:
        cached_logits, cache = inference_runtime._forward_cached(
            weights, metadata, [token], cache
        )

    # Retained KV entries preserve each token's earlier-layer context. The
    # equivalent full-pass reference therefore applies a causal sliding mask
    # across the complete stream, rather than restarting positions at tokens[-8:].
    expected = inference_runtime._forward(
        weights, metadata, tokens, sliding_window=metadata["max_seq_len"]
    )
    np.testing.assert_allclose(cached_logits, expected, rtol=3e-4, atol=3e-5)
    assert cache["position"] == len(tokens)
    assert cache["length"] == metadata["max_seq_len"]
    assert metadata["_rotary_inv_freq"] is rotary_frequencies


def test_cached_forward_keeps_pinned_system_prefix_when_window_slides() -> None:
    torch.manual_seed(18)
    tokenizer = CharTokenizer.default()
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=8,
        d_model=16,
        n_heads=4,
        n_layers=1,
    ).eval()
    weights = {
        name: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, value in model.state_dict().items()
    }
    metadata = {
        "max_seq_len": 8,
        "d_model": 16,
        "n_heads": 4,
        "n_layers": 1,
    }
    tokens = [4, 18, 31, 42, 8, 2, 17, 23, 11, 9, 15, 6]
    _, cache = inference_runtime._forward_cached(
        weights, metadata, tokens[:8], pinned_prefix_tokens=2
    )
    pinned_keys = cache["layers"][0][0][:, :2, :].copy()
    pinned_values = cache["layers"][0][1][:, :2, :].copy()

    for token in tokens[8:]:
        _, cache = inference_runtime._forward_cached(
            weights, metadata, [token], cache
        )

    np.testing.assert_array_equal(cache["layers"][0][0][:, :2, :], pinned_keys)
    np.testing.assert_array_equal(cache["layers"][0][1][:, :2, :], pinned_values)
    assert cache["pinned_length"] == 2
    assert cache["length"] == metadata["max_seq_len"]
    assert cache["position"] == len(tokens)


def test_generate_stream_yields_incremental_text_and_accepts_file_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = CharTokenizer.default()
    vocabulary = list(tokenizer.vocabulary)
    lookup = {token: index for index, token in enumerate(vocabulary)}
    generated_tokens = iter([lookup["h"], lookup["i"]])
    loaded = {
        "weights": {},
        "metadata": {
            "model": {"max_seq_len": 768, "d_model": 16, "n_heads": 4, "n_layers": 1},
            "tokenizer": {"type": "char", "vocabulary": vocabulary},
        },
        "sha256": "a" * 64,
    }
    monkeypatch.setattr(inference_runtime, "_MODEL", None)
    monkeypatch.setattr(inference_runtime, "_evict_if_idle_locked", lambda now: None)
    monkeypatch.setattr(inference_runtime, "_load_model_locked", lambda: loaded)
    monkeypatch.setattr(inference_runtime, "_touch_model_locked", lambda: None)
    monkeypatch.setattr(inference_runtime, "_forward_cached", lambda weights, model, tokens, cache=None, progress_callback=None: (progress_callback(1, 1) if progress_callback else None) or (np.zeros(len(vocabulary), dtype=np.float32), {"position": (cache["position"] if cache else 0) + len(tokens), "layers": []}))
    monkeypatch.setattr(inference_runtime, "_sample", lambda *args, **kwargs: next(generated_tokens))

    events = list(inference_runtime.generate_stream(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "file", "content": "notes.txt: sample file content"},
            {"role": "user", "content": "Say hi."},
        ],
        max_new_tokens=2,
        chunk_tokens=1,
    ))

    assert [event["status"] for event in events if event["event"] == "status"] == ["loading_model", "connecting"]
    progress = [event["progress"] for event in events if event["event"] == "progress"]
    assert progress[0] == 0
    assert progress[-1] == 100
    assert progress == sorted(progress)
    assert len(progress) == len(set(progress))
    assert 45 in progress and 60 in progress
    assert next(i for i, event in enumerate(events) if event.get("progress") == 100) < next(
        i for i, event in enumerate(events) if event["event"] == "delta"
    )
    assert [event["text"] for event in events if event["event"] == "delta"] == ["h", "i"]
    assert events[-1]["event"] == "done"
    assert events[-1]["text"] == "hi"
    assert events[-1]["model"] == "purr-1.0"
    context_event = next(event for event in events if event["event"] == "context")
    usage = context_event["contextUsage"]
    assert usage["limit"] == 768
    assert events[-1]["generation_limit"] == 2
    assert usage["afterUser"]["total"] == sum(
        usage["afterUser"][role] for role in ("system", "user", "assistant", "other")
    )
    assert usage["afterUser"]["system"] > 0
    assert usage["afterUser"]["user"] > 0
    assert usage["afterUser"]["assistant"] > 0
    assert usage["userDelta"]["total"] == (
        usage["afterUser"]["total"] - usage["beforeUser"]["total"]
    )
    final_usage = events[-1]["contextUsage"]
    assert final_usage["afterAssistant"] is not None
    assert final_usage["assistantDelta"]["total"] == (
        final_usage["afterAssistant"]["total"] - usage["afterUser"]["total"]
    )
    assert 0 <= final_usage["afterAssistant"]["total"] <= final_usage["limit"]


def test_generate_stream_does_not_emit_whitespace_only_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = CharTokenizer.default()
    vocabulary = list(tokenizer.vocabulary)
    lookup = {token: index for index, token in enumerate(vocabulary)}
    generated_tokens = iter([lookup[" "], lookup[" "], lookup["h"], lookup["i"]])
    loaded = {
        "weights": {},
        "metadata": {
            "model": {"max_seq_len": 768, "d_model": 16, "n_heads": 4, "n_layers": 1},
            "tokenizer": {"type": "char", "vocabulary": vocabulary},
        },
        "sha256": "b" * 64,
    }
    monkeypatch.setattr(inference_runtime, "_evict_if_idle_locked", lambda now: None)
    monkeypatch.setattr(inference_runtime, "_load_model_locked", lambda: loaded)
    monkeypatch.setattr(inference_runtime, "_touch_model_locked", lambda: None)
    monkeypatch.setattr(inference_runtime, "_forward_cached", lambda weights, model, tokens, cache=None, progress_callback=None: ((progress_callback(1, 1) if progress_callback else None) or (np.zeros(len(vocabulary), dtype=np.float32), {"position": (cache["position"] if cache else 0) + len(tokens), "layers": []})))
    monkeypatch.setattr(inference_runtime, "_sample", lambda *args, **kwargs: next(generated_tokens))

    events = list(inference_runtime.generate_stream(
        [{"role": "user", "content": "Say hi."}],
        max_new_tokens=4,
        chunk_tokens=1,
    ))
    deltas = [event["text"] for event in events if event["event"] == "delta"]

    assert deltas
    assert all(delta.strip() for delta in deltas)
    assert "".join(deltas) == "  hi"


@pytest.mark.parametrize(
    "role",
    [
        "tool_call:assistant",
        "tool_call:result->assistant",
        "mcp_tool_call:assistant",
        "mcp_tool_call:result->assistant",
    ],
)
def test_generate_stream_accepts_native_tool_and_mcp_roles(
    monkeypatch: pytest.MonkeyPatch,
    role: str,
) -> None:
    tokenizer = CharTokenizer.default()
    vocabulary = list(tokenizer.vocabulary)
    lookup = {token: index for index, token in enumerate(vocabulary)}
    generated_tokens = iter([lookup["o"], lookup["k"]])
    loaded = {
        "weights": {},
        "metadata": {
            "model": {"max_seq_len": 768, "d_model": 16, "n_heads": 4, "n_layers": 1},
            "tokenizer": {"type": "char", "vocabulary": vocabulary},
        },
        "sha256": "c" * 64,
    }
    monkeypatch.setattr(inference_runtime, "_evict_if_idle_locked", lambda now: None)
    monkeypatch.setattr(inference_runtime, "_load_model_locked", lambda: loaded)
    monkeypatch.setattr(inference_runtime, "_touch_model_locked", lambda: None)
    monkeypatch.setattr(inference_runtime, "_forward_cached", lambda weights, model, tokens, cache=None, progress_callback=None: (progress_callback(1, 1) if progress_callback else None) or (np.zeros(len(vocabulary), dtype=np.float32), {"position": (cache["position"] if cache else 0) + len(tokens), "layers": []}))
    monkeypatch.setattr(inference_runtime, "_sample", lambda *args, **kwargs: next(generated_tokens))

    events = list(inference_runtime.generate_stream(
        [
            {"role": "system", "content": "Use the tool trace as conversation context."},
            {"role": "user", "content": "Search for a useful result."},
            {"role": role, "content": "{\"name\":\"search\",\"arguments\":{\"query\":\"example\"}}"},
            {"role": "tool_call:result->assistant", "content": "Found a result."},
            {"role": "user", "content": "Summarize the result."},
        ],
        max_new_tokens=2,
        chunk_tokens=1,
    ))

    assert "".join(event["text"] for event in events if event["event"] == "delta") == "ok"
    assert events[-1]["event"] == "done"


def test_numpy_bpe_tokenizer_matches_training_tokenizer_including_eos() -> None:
    tokenizer = BPETokenizer.from_text(
        "The curious cat learns useful words. A small model studies language.",
        vocab_size=64,
    )
    metadata = {
        "tokenizer": {
            "type": "bpe",
            "vocabulary": list(tokenizer.vocabulary),
            "merges": [list(pair) for pair in tokenizer.merges],
        }
    }
    encode, decode, eos = inference_runtime._tokenizer_from_metadata(metadata)
    source = "The curious cat." + EOS_TOKEN + "A small model."
    expected = tokenizer.encode(source)

    assert encode(source) == expected
    assert eos == tokenizer.eos_token_id
    assert decode(expected) == tokenizer.decode(expected)


def test_numpy_forward_matches_pytorch_reference_with_bpe() -> None:
    torch.manual_seed(8)
    tokenizer = BPETokenizer.from_text(
        "The cat learns language. Programming uses variables and functions.",
        vocab_size=64,
    )
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        d_model=16,
        n_heads=4,
        n_layers=2,
    ).eval()
    weights = {
        name: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, value in model.state_dict().items()
    }
    tokens = tokenizer.encode("The cat learns.")
    with torch.no_grad():
        expected = model(torch.tensor([tokens], dtype=torch.long))[0, -1].cpu().numpy()

    actual = inference_runtime._forward(
        weights,
        {
            "max_seq_len": 32,
            "d_model": 16,
            "n_heads": 4,
            "n_layers": 2,
        },
        tokens,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)


def test_runtime_default_system_prompt_matches_training_prompt() -> None:
    from catai.chat_dataset import DEFAULT_STATE, state_system_message

    assert inference_runtime.DEFAULT_SYSTEM_PROMPT == state_system_message(DEFAULT_STATE)["content"]
    assert len(CharTokenizer.default().encode(inference_runtime.DEFAULT_SYSTEM_PROMPT)) < 767


def test_runtime_message_serialization_matches_sft_eos_format() -> None:
    messages = [
        {"role": "system", "content": "System context."},
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "content": "First answer."},
        {"role": "tool_call:assistant", "content": "demo tool call"},
        {"role": "tool_call:result->assistant", "content": "Tool result."},
        {"role": "user", "content": "Continue."},
    ]
    expected = (
        "<|system|>\nSystem context.\n"
        "<|user|>\nFirst question?\n"
        "<|assistant|>\nFirst answer.\n<EOS>"
        "<|tool_call:assistant|>\ndemo tool call\n<EOS>"
        "<|tool_call:result->assistant|>\nTool result.\n"
        "<|user|>\nContinue.\n"
        "<|assistant|>\n"
    )
    assert inference_runtime._serialize_messages(messages) == expected


def test_runtime_prepends_canonical_system_prompt_to_custom_system_message() -> None:
    prepared = inference_runtime._ensure_default_system_message([
        {"role": "system", "content": "Use concise answers."},
        {"role": "user", "content": "Hello."},
    ])

    assert prepared[0] == {
        "role": "system",
        "content": inference_runtime.DEFAULT_SYSTEM_PROMPT + "\nUse concise answers.",
    }
    assert prepared[1] == {"role": "user", "content": "Hello."}


def test_runtime_does_not_duplicate_canonical_system_prompt() -> None:
    prepared = inference_runtime._ensure_default_system_message([
        {"role": "system", "content": inference_runtime.DEFAULT_SYSTEM_PROMPT},
        {"role": "system", "content": "Use concise answers."},
        {"role": "user", "content": "Hello."},
    ])

    assert prepared[0]["content"] == (
        inference_runtime.DEFAULT_SYSTEM_PROMPT + "\nUse concise answers."
    )
    assert len([message for message in prepared if message["role"] == "system"]) == 1


@pytest.mark.parametrize(
    "role",
    [
        "assistant:Gemini",
        "assistant:Claude",
        "assistant:ChatGPT",
        "assistant:Qwen",
        "assistant:DeepSeek",
    ],
)
def test_runtime_multi_agent_assistant_roles_receive_sft_eos(role: str) -> None:
    serialized = inference_runtime._serialize_messages([
        {"role": "user", "content": "Question."},
        {"role": role, "content": "Answer."},
    ])

    assert f"<|{role}|>\nAnswer.\n<EOS>" in serialized



def test_numpy_cached_forward_matches_full_forward_across_incremental_tokens() -> None:
    torch.manual_seed(12)
    tokenizer = CharTokenizer.default()
    model = CatAI(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=16,
        d_model=16,
        n_heads=4,
        n_layers=2,
    ).eval()
    weights = {
        name: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, value in model.state_dict().items()
    }
    metadata = {
        "max_seq_len": 16,
        "d_model": 16,
        "n_heads": 4,
        "n_layers": 2,
    }
    prompt = [4, 18, 31, 42, 8]
    with torch.no_grad():
        expected_prompt = model(torch.tensor([prompt]))[0, -1].cpu().numpy()
    actual_prompt, cache = inference_runtime._forward_cached(
        weights, metadata, prompt
    )
    np.testing.assert_allclose(actual_prompt, expected_prompt, rtol=2e-4, atol=2e-5)

    extended = prompt + [7]
    with torch.no_grad():
        expected_next = model(torch.tensor([extended]))[0, -1].cpu().numpy()
    actual_next, cache = inference_runtime._forward_cached(
        weights, metadata, [7], cache
    )
    np.testing.assert_allclose(actual_next, expected_next, rtol=2e-4, atol=2e-5)
    assert cache["position"] == len(extended)

    assert cache["max_seq_len"] == 16
    assert len(cache["layers"]) == model.n_layers
    for keys, values in cache["layers"]:
        assert keys.shape == (model.n_heads, model.context_length, model.d_model // model.n_heads)
        assert values.shape == keys.shape


def test_context_fitting_keeps_recent_messages_at_message_boundaries() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "An older message with lots of unnecessary history."},
        {"role": "assistant", "content": "An older response with lots of unnecessary history."},
        {"role": "user", "content": "Keep this latest question intact."},
    ]

    fitted, tokens = inference_runtime._fit_messages_to_context(
        messages, tokenizer.encode, context_length=120
    )

    assert fitted[0] == messages[0]
    assert fitted[-1] == messages[-1]
    assert len(tokens) <= 120
    assert all(message in messages for message in fitted)


def test_retrieved_history_survives_final_runtime_context_fit() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Remember that my favorite animal is the axolotl."},
        {"role": "assistant", "content": "I'll keep that in mind."},
        {"role": "user", "content": "We also discussed gardening and roses."},
        {"role": "assistant", "content": "Roses are flowering plants."},
        {"role": "user", "content": "What was my favorite animal again?"},
    ]

    selected, stats = context_engine.prepare_context(
        messages,
        tokenizer.encode,
        tokenizer.decode,
        inference_runtime._serialize_messages,
        active_context_limit=190,
        chunk_size=128,
        segment_size=128,
    )
    final_messages, tokens = inference_runtime._fit_messages_to_context_if_needed(
        selected, tokenizer.encode, context_length=190
    )

    assert stats["segmentsSelected"] >= 1
    assert final_messages == selected
    assert any("axolotl" in message["content"].lower() for message in final_messages[1:-1])
    assert len(tokens) <= 190


def test_context_fitting_truncates_only_the_latest_message_when_necessary() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "X" * 300},
    ]

    fitted, tokens = inference_runtime._fit_messages_to_context(
        messages, tokenizer.encode, context_length=80
    )

    assert fitted[0] == messages[0]
    assert fitted[-1]["content"]
    assert len(fitted[-1]["content"]) < len(messages[-1]["content"])
    assert len(tokens) <= 80


def test_context_fitting_rejects_a_system_prompt_that_fills_window() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "S" * 100},
        {"role": "user", "content": "Latest question."},
    ]

    with pytest.raises(ValueError, match="system prompt requires"):
        inference_runtime._fit_messages_to_context(
            messages, tokenizer.encode, context_length=40
        )


def test_runtime_sampler_applies_repetition_penalty_to_generated_tokens() -> None:
    logits = np.array([0.0, 4.0, 3.0], dtype=np.float32)
    rng = np.random.default_rng(3)

    selected = inference_runtime._sample(
        logits,
        temperature=0.01,
        top_k=3,
        rng=rng,
        generated_tokens=[1],
        repetition_penalty=2.0,
    )

    assert selected == 2


def test_runtime_sampler_blocks_repeated_ngrams_when_enabled() -> None:
    logits = np.array([0.0, 1.0, 10.0], dtype=np.float32)
    rng = np.random.default_rng(3)

    selected = inference_runtime._sample(
        logits,
        temperature=0.01,
        top_k=3,
        rng=rng,
        generated_tokens=[0, 1, 0],
        no_repeat_ngram_size=2,
    )

    assert selected != 1

@pytest.mark.parametrize(
    ("context_length", "prompt_tokens", "requested_tokens", "expected"),
    [
        (768, 200, 100, 100),
        (768, 700, 200_000, 200_000),
        (768, 767, 200_000, 200_000),
        (768, 768, 200_000, 0),
        (768, 900, 200_000, 0),
        (768, 200, 2, 2),
    ],
)
def test_generation_token_budget_uses_rolling_context_windows(
    context_length: int,
    prompt_tokens: int,
    requested_tokens: int,
    expected: int,
) -> None:
    assert inference_runtime._generation_token_budget(
        context_length, prompt_tokens, requested_tokens
    ) == expected


def test_generate_stream_continues_after_rolling_window_fills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = CharTokenizer.default()
    vocabulary = list(tokenizer.vocabulary)
    token_id = vocabulary.index("x")
    generated_tokens = iter([token_id] * 140)
    loaded = {
        "weights": {},
        "metadata": {
            "model": {"max_seq_len": 128, "d_model": 16, "n_heads": 4, "n_layers": 1},
            "tokenizer": {"type": "char", "vocabulary": vocabulary},
        },
        "sha256": "d" * 64,
    }
    cache_lengths: list[int] = []

    def fake_forward_cached(weights, model, tokens, cache=None, progress_callback=None):
        if cache is None:
            position = len(tokens)
            length = min(len(tokens), model["max_seq_len"])
        else:
            position = cache["position"] + len(tokens)
            length = min(model["max_seq_len"], cache["length"] + len(tokens))
        next_cache = {"position": position, "length": length, "layers": []}
        cache_lengths.append(length)
        if progress_callback is not None:
            progress_callback(1, 1)
        return np.zeros(len(vocabulary), dtype=np.float32), next_cache

    monkeypatch.setattr(inference_runtime, "_MODEL", None)
    monkeypatch.setattr(inference_runtime, "_evict_if_idle_locked", lambda now: None)
    monkeypatch.setattr(inference_runtime, "_load_model_locked", lambda: loaded)
    monkeypatch.setattr(inference_runtime, "_touch_model_locked", lambda: None)
    monkeypatch.setattr(inference_runtime, "_ensure_default_system_message", lambda messages: messages)
    monkeypatch.setattr(inference_runtime, "_forward_cached", fake_forward_cached)
    monkeypatch.setattr(inference_runtime, "_sample", lambda *args, **kwargs: next(generated_tokens))

    events = list(inference_runtime.generate_stream(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Say x repeatedly."},
        ],
        max_new_tokens=140,
        chunk_tokens=16,
    ))

    done = events[-1]
    assert done["event"] == "done"
    assert done["tokens_out"] == 140
    assert done["generation_limit"] == 140
    assert max(cache_lengths) == 128


def test_inference_allows_200k_generation_limit_and_rejects_values_above_it() -> None:
    assert inference_runtime.MAX_NEW_TOKENS == 200_000

    with pytest.raises(ValueError, match="between 1 and 200000"):
        next(inference_runtime.generate_stream(
            [{"role": "user", "content": "Generate a long response."}],
            max_new_tokens=200_001,
        ))

