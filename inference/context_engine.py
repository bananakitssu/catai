"""Bounded, relevance-ranked retrieval over a large logical conversation history.

The model still receives at most its checkpoint context length. This module
searches a larger history (up to 200k tokens) by splitting it into 1024-token
storage chunks and selecting compact excerpts for the active model window.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable

LOGICAL_CONTEXT_LIMIT = 200_000
STORAGE_CHUNK_TOKENS = 1_024
RETRIEVAL_SEGMENT_TOKENS = 256
MAX_RETRIEVAL_CANDIDATES = 512
_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_ASSISTANT_ROLES = frozenset({
    "assistant", "tool_call:assistant", "mcp_tool_call:assistant",
    "assistant:Gemini", "assistant:Claude", "assistant:ChatGPT",
    "assistant:Qwen", "assistant:DeepSeek",
})


def _terms(text: str) -> Counter[str]:
    return Counter(token.lower() for token in _TOKEN_PATTERN.findall(text))


def _message_token_count(message: dict[str, str], encode: Callable[[str], list[int]]) -> int:
    role = message["role"]
    serialized = f"<|{role}|>\n{message['content']}\n"
    if role in _ASSISTANT_ROLES:
        serialized += "<EOS>"
    return len(encode(serialized))


def _cap_history(
    messages: list[dict[str, str]],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    logical_limit: int,
) -> tuple[list[dict[str, str]], int, bool]:
    """Keep the system and latest message, trimming the oldest history first."""
    if not messages:
        return [], 0, False
    if len(messages) == 1:
        count = _message_token_count(messages[0], encode)
        return messages, min(count, logical_limit), count > logical_limit

    system, latest = messages[0], messages[-1]
    system_count = _message_token_count(system, encode)
    latest_count = _message_token_count(latest, encode)
    if system_count + latest_count > logical_limit:
        # Preserve the system message and the tail of the newest message when
        # the newest turn alone would exceed the complete logical budget.
        overhead = _message_token_count({**latest, "content": ""}, encode)
        available = max(0, logical_limit - system_count - overhead)
        latest_ids = encode(latest["content"])
        latest = {
            **latest,
            "content": decode(latest_ids[-available:]) if available else "",
        }
        return [system, latest], min(
            logical_limit,
            _message_token_count(system, encode) + _message_token_count(latest, encode),
        ), True

    remaining = logical_limit - system_count - latest_count
    kept_reversed: list[dict[str, str]] = []
    truncated = False

    for message in reversed(messages[1:-1]):
        message_count = _message_token_count(message, encode)
        if message_count <= remaining:
            kept_reversed.append(message)
            remaining -= message_count
            continue

        overhead = _message_token_count({**message, "content": ""}, encode)
        available = max(0, remaining - overhead)
        ids = encode(message["content"])
        if available:
            kept_reversed.append({**message, "content": decode(ids[-available:])})
        truncated = True
        remaining = 0
        break

    capped = [system, *reversed(kept_reversed), latest]
    total = sum(_message_token_count(message, encode) for message in capped)
    return capped, min(total, logical_limit), truncated or total > logical_limit


def _make_storage_chunks(
    messages: list[dict[str, str]],
    encode: Callable[[str], list[int]],
    chunk_size: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages[1:-1], start=1):
        token_ids = encode(message["content"])
        for chunk_index, start in enumerate(range(0, len(token_ids), chunk_size)):
            end = min(len(token_ids), start + chunk_size)
            part = token_ids[start:end]
            if part:
                chunks.append({
                    "message_index": message_index,
                    "chunk_index": chunk_index,
                    "role": message["role"],
                    "token_ids": part,
                    "start": start,
                })
    return chunks


def _rank_segments(
    chunks: list[dict[str, Any]],
    query: str,
    decode: Callable[[list[int]], str],
    segment_size: int,
    max_candidates: int,
) -> list[dict[str, Any]]:
    query_terms = set(_terms(query))
    documents: list[dict[str, Any]] = []
    for chunk in chunks:
        ids = chunk["token_ids"]
        for segment_index, start in enumerate(range(0, len(ids), segment_size)):
            part = ids[start:start + segment_size]
            text = decode(part)
            documents.append({
                **chunk,
                "segment_index": segment_index,
                "segment_tokens": part,
                "segment_text": text,
            })

    if not documents:
        return []
    term_counts = [_terms(doc["segment_text"]) for doc in documents]
    document_frequency: Counter[str] = Counter()
    lengths = []
    for counts in term_counts:
        document_frequency.update(counts.keys())
        lengths.append(sum(counts.values()))
    average_length = max(1.0, sum(lengths) / max(1, len(lengths)))
    total_documents = len(documents)
    newest_message_index = max(
        (int(chunk["message_index"]) for chunk in chunks),
        default=1,
    )

    for index, doc in enumerate(documents):
        counts = term_counts[index]
        length = max(1, lengths[index])
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = math.log(1.0 + (total_documents - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            score += idf * (frequency * 2.5) / (frequency + 1.5 * (0.25 + 0.75 * length / average_length))
        # Normalize by message position, not chunk count: one long message may
        # produce many chunks, but that must not weaken the recency prior.
        score += 0.08 * (doc["message_index"] / max(1, newest_message_index))
        doc["score"] = score

    documents.sort(
        key=lambda item: (item["score"], item["message_index"], item["start"], item["segment_index"]),
        reverse=True,
    )
    return documents[:max_candidates]


def prepare_context(
    messages: list[dict[str, str]],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    serialize: Callable[[list[dict[str, str]]], str],
    active_context_limit: int,
    *,
    logical_limit: int = LOGICAL_CONTEXT_LIMIT,
    chunk_size: int = STORAGE_CHUNK_TOKENS,
    segment_size: int = RETRIEVAL_SEGMENT_TOKENS,
    max_candidates: int = MAX_RETRIEVAL_CANDIDATES,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Select relevant history while preserving the system prompt and latest turn."""
    if not messages:
        return [], {
            "logicalLimit": logical_limit, "logicalTokens": 0,
            "logicalTruncated": False, "chunkSize": chunk_size,
            "chunksTotal": 0, "chunksSelected": 0,
            "segmentsSelected": 0, "retrievalTokens": 0,
        }

    capped, logical_tokens, logical_truncated = _cap_history(
        messages, encode, decode, logical_limit
    )
    empty_stats = {
        "logicalLimit": logical_limit,
        "logicalTokens": logical_tokens,
        "logicalTruncated": logical_truncated,
        "chunkSize": chunk_size,
        "chunksTotal": 0,
        "chunksSelected": 0,
        "segmentsSelected": 0,
        "retrievalTokens": 0,
    }
    if len(capped) <= 2:
        return capped, empty_stats

    system, latest = capped[0], capped[-1]
    base_messages = [system, latest]
    if len(encode(serialize(base_messages))) >= active_context_limit:
        return base_messages, empty_stats

    chunks = _make_storage_chunks(capped, encode, chunk_size)
    # Include several recent user turns so short follow-ups such as "what about
    # them?" can still retrieve the subject introduced in the preceding turn.
    recent_user_messages = [
        message["content"] for message in capped if message["role"] == "user"
    ][-4:]
    query = "\\n".join(recent_user_messages) or latest["content"]
    ranked = _rank_segments(chunks, query, decode, segment_size, max_candidates)

    selected: list[tuple[tuple[int, int, int], dict[str, str]]] = []
    selected_ranges: set[tuple[int, int, int]] = set()
    selected_parent_chunks: set[tuple[int, int]] = set()
    retrieval_tokens = 0
    for candidate in ranked:
        identity = (
            candidate["message_index"],
            candidate["chunk_index"],
            candidate["segment_index"],
        )
        if identity in selected_ranges:
            continue
        text = candidate["segment_text"]
        if not text.strip():
            continue
        proposed_message = {"role": candidate["role"], "content": text}
        trial = [system, *(message for _, message in selected), proposed_message, latest]
        if len(encode(serialize(trial))) > active_context_limit:
            continue
        selected.append((identity, proposed_message))
        selected_ranges.add(identity)
        selected_parent_chunks.add((candidate["message_index"], candidate["chunk_index"]))
        retrieval_tokens += len(candidate["segment_tokens"])

    # Model input order must match the original conversation chronology.
    selected.sort(key=lambda item: item[0])
    ordered_history = [message for _, message in selected]
    prepared = [system, *ordered_history, latest]
    stats = {
        **empty_stats,
        "chunksTotal": len(chunks),
        "chunksSelected": len(selected_parent_chunks),
        "segmentsSelected": len(selected_ranges),
        "retrievalTokens": retrieval_tokens,
    }
    return prepared, stats
