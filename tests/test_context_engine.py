from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))

from catai.tokenizer import CharTokenizer
import context_engine


def _serialize(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role = message["role"]
        parts.append(f"<|{role}|>\n{message['content']}\n")
        if role == "assistant":
            parts.append("<EOS>")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def test_chunked_context_retrieves_relevant_history_within_active_window() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "An unrelated older note about gardening and soil."},
        {"role": "assistant", "content": "Otters build rafts from kelp and sometimes hold hands while sleeping."},
        {"role": "user", "content": "What did I say about otters?"},
    ]

    selected, stats = context_engine.prepare_context(
        messages,
        tokenizer.encode,
        tokenizer.decode,
        _serialize,
        active_context_limit=220,
        chunk_size=128,
        segment_size=32,
    )

    assert selected[0] == messages[0]
    assert selected[-1] == messages[-1]
    assert any("otters" in message["content"].lower() for message in selected[1:-1])
    assert len(tokenizer.encode(_serialize(selected))) <= 220
    assert stats["logicalLimit"] == 200_000
    assert stats["chunksTotal"] >= 1
    assert stats["segmentsSelected"] >= 1
    assert stats["retrievalTokens"] > 0


def test_chunked_context_caps_history_at_200k_logical_tokens() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "A" * 150_000},
        {"role": "assistant", "content": "B" * 100_000},
        {"role": "user", "content": "Latest question."},
    ]

    selected, stats = context_engine.prepare_context(
        messages,
        tokenizer.encode,
        tokenizer.decode,
        _serialize,
        active_context_limit=1024,
    )

    assert selected[0] == messages[0]
    assert selected[-1] == messages[-1]
    assert stats["logicalTokens"] <= 200_000
    assert stats["logicalTruncated"] is True


def test_storage_chunks_default_to_1024_tokens() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "x" * 2500},
        {"role": "user", "content": "Find x."},
    ]

    chunks = context_engine._make_storage_chunks(
        messages, tokenizer.encode, context_engine.STORAGE_CHUNK_TOKENS
    )

    assert [len(chunk["token_ids"]) for chunk in chunks] == [1024, 1024, 452]


def test_chunked_context_caps_an_oversized_latest_message() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q" * 210_000},
    ]

    selected, stats = context_engine.prepare_context(
        messages,
        tokenizer.encode,
        tokenizer.decode,
        _serialize,
        active_context_limit=1024,
    )

    assert selected[0] == messages[0]
    assert selected[-1]["content"]
    assert len(selected[-1]["content"]) < len(messages[-1]["content"])
    assert stats["logicalTokens"] <= 200_000
    assert stats["logicalTruncated"] is True



def test_follow_up_retrieval_uses_recent_user_turns() -> None:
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
        _serialize,
        active_context_limit=190,
        chunk_size=128,
        segment_size=128,
    )

    assert selected[0] == messages[0]
    assert selected[-1] == messages[-1]
    assert any("axolotl" in message["content"].lower() for message in selected[1:-1])
    assert stats["segmentsSelected"] >= 1


def test_recency_prior_uses_message_position_not_chunk_count() -> None:
    tokenizer = CharTokenizer.default()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "a" * 20},
        {"role": "assistant", "content": "b" * 20},
        {"role": "user", "content": "c" * 20},
        {"role": "user", "content": "Latest question."},
    ]
    chunks = context_engine._make_storage_chunks(
        messages, tokenizer.encode, chunk_size=5
    )

    ranked = context_engine._rank_segments(
        chunks,
        "terms that do not occur in the history",
        tokenizer.decode,
        segment_size=5,
        max_candidates=512,
    )

    latest_history_scores = [
        item["score"] for item in ranked if item["message_index"] == 3
    ]
    assert len(chunks) > 3
    assert latest_history_scores
    assert all(abs(score - 0.08) < 1e-9 for score in latest_history_scores)
