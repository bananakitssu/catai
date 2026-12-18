"""Bounded, relevance-ranked retrieval over a large logical conversation history.

The model still receives at most its checkpoint context length. This module
lets the API retain and search a much larger history (up to 200k tokens) by
splitting it into 1024-token storage chunks and selecting compact excerpts.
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


def _terms(text: str) -> Counter[str]:
    return Counter(token.lower() for token in _TOKEN_PATTERN.findall(text))


def _message_token_count(message: dict[str, str], encode: Callable[[str], list[int]]) -> int:
    role = message["role"]
    serialized = f"<|{role}|>\n{message['content']}\n"
    if role in ("assistant", "tool_call:assistant", "mcp_tool_call:assistant",
                "assistant:Gemini", "assistant:Claude", "assistant:ChatGPT",
                "assistant:Qwen", "assistant:DeepSeek"):
        serialized += "<EOS>"
    return len(encode(serialized))


def _cap_history(
    messages: list[dict[str, str]],
    encode: Callable[[str], list[int]],
    logical_limit: int,
) -> tuple[list[dict[str, str]], int, bool]:
    """Keep system and latest message, trimming the oldest history first."""
    if not messages:
        return [], 0, False
    if len(messages) == 1:
        count = _message_token_count(messages[0], encode)
        return messages, min(count, logical_limit), count > logical_limit

    system, latest = messages[0], messages[-1]
    system_count = _message_token_count(system, encode)
    latest_count = _message_token_count(latest, encode)
    remaining = max(0, logical_limit - system_count - latest_count)
    kept_reversed: list[dict[str, str]] = []
    history_truncated = False

    for message in reversed(messages[1:-1]):
        message_count = _message_token_count(message, encode)
        if message_count <= remaining:
            kept_reversed.append(message)
            remaining -= message_count
            continue

        available = max(0, remaining)
        content_tokens = encode(message["content"])
        # Reserve a small allowance for the message role marker.
        take = min(len(content_tokens), available)
        if take:
            kept_reversed.append({**message, "content": message["content"] if take == len(content_tokens) else _decode_tail(content_tokens, take)})
        history_truncated = True
        remaining = 0
        break

    capped = [system, *reversed(kept_reversed), latest]
    total = sum(_message_token_count(message, encode) for message in capped)
    return capped, min(total, logical_limit), history_truncated or total > logical_limit


def _decode_tail(tokens: list[int], count: int) -> str:
    # Replaced by the caller-specific decoder in prepare_context.
    return ""


def _make_storage_chunks(
    messages: list[dict[str, str]],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    chunk_size: int,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages[1:-1], start=1):
        token_ids = encode(message["content"])
        for chunk_index, start in enumerate(range(0, len(token_ids), chunk_size)):
            end = min(len(token_ids), start + chunk_size)
            part = token_ids[start:end]
            if not part:
                continue
            chunks.append({
                "message_index": message_index,
                "chunk_index": chunk_index,
                "role": message["role"],
                "token_ids": part,
                "text": decode(part),
                "start": start,
                "end": end,
            })
    return chunks


def _rank_segments(
    chunks: list[dict[str, Any]],
    query: str,
    segment_size: int,
    max_candidates: int,
) -> list[dict[str, Any]]:
    query_terms = set(_terms(query))
    documents: list[dict[str, Any]] = []
    for chunk in chunks:
        ids = chunk["token_ids"]
        for segment_index, start in enumerate(range(0, len(ids), segment_size)):
            part = ids[start:start + segment_size]
            text = chunk["text"] if len(part) == len(ids) else None
            documents.append({
                **chunk,
                "segment_index": segment_index,
                "segment_tokens": part,
                "segment_text": text,
            })

    if not documents:
        return []
    term_counts = [_terms(doc["segment_text"] if doc["segment_text"] is not None else "") for doc in documents]
    # Segment text for partial chunks is decoded lazily by prepare_context.
    document_frequency: Counter[str] = Counter()
    lengths = []
    for counts in term_counts:
        document_frequency.update(counts.keys())
        lengths.append(sum(counts.values()))
    average_length = max(1.0, sum(lengths) / max(1, len(lengths)))
    total_documents = len(documents)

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
        # A modest recency prior preserves conversational continuity when
        # lexical relevance is similar, without overpowering a strong match.
        score += 0.08 * (doc["message_index"] / max(1, len(chunks)))
        doc["score"] = score

    documents.sort(key=lambda item: (item["score"], item["message_index"], item["start"]), reverse=True)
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
    """Select relevant history while preserving the latest turn and system prompt."""
    if not messages:
        return [], {
            "logicalLimit": logical_limit,
            "logicalTokens": 0,
            "logicalTruncated": False,
            "chunkSize": chunk_size,
            "chunksTotal": 0,
            "chunksSelected": 0,
            "segmentsSelected": 0,
            "retrievalTokens": 0,
        }

    capped, logical_tokens, logical_truncated = _cap_history(messages, encode, logical_limit)
    # If the cap cut through a message, preserve its exact token tail.
    # _cap_history only needs to trim in oversized histories; rebuild that
    # edge case with the tokenizer's decoder rather than retaining raw text.
    if logical_truncated:
        system, latest = capped[0], capped[-1]
        budget = max(0, logical_limit - _message_token_count(system, encode) - _message_token_count(latest, encode))
        rebuilt: list[dict[str, str]] = []
        for message in reversed(messages[1:-1]):
            ids = encode(message["content"])
            message_cost = _message_token_count(message, encode)
            if message_cost <= budget:
                rebuilt.append(message)
                budget -= message_cost
            elif budget > 0:
                rebuilt.append({**message, "content": decode(ids[-budget:])})
                budget = 0
                break
            else:
                break
        capped = [system, *reversed(rebuilt), latest]
        logical_tokens = min(
            logical_limit,
            sum(_message_token_count(message, encode) for message in capped),
        )

    if len(capped) <= 2:
        return capped, {
            "logicalLimit": logical_limit,
            "logicalTokens": logical_tokens,
            "logicalTruncated": logical_truncated,
            "chunkSize": chunk_size,
            "chunksTotal": 0,
            "chunksSelected": 0,
            "segmentsSelected": 0,
            "retrievalTokens": 0,
        }

    system, latest = capped[0], capped[-1]
    base_messages = [system, latest]
    base_cost = len(encode(serialize(base_messages)))
    if base_cost >= active_context_limit:
        return base_messages, {
            "logicalLimit": logical_limit,
            "logicalTokens": logical_tokens,
            "logicalTruncated": logical_truncated,
            "chunkSize": chunk_size,
            "chunksTotal": 0,
            "chunksSelected": 0,
            "segmentsSelected": 0,
            "retrievalTokens": 0,
        }

    chunks = _make_storage_chunks(capped, encode, decode, chunk_size)
    query = next(
        (message["content"] for message in reversed(capped) if message["role"] == "user"),
        latest["content"],
    )
    ranked = _rank_segments(chunks, query, segment_size, max_candidates)

    selected: list[dict[str, str]] = []
    selected_ranges: set[tuple[int, int]] = set()
    selected_parent_chunks: set[tuple[int, int]] = set()
    retrieval_tokens = 0
    for candidate in ranked:
        identity = (candidate["message_index"], candidate["chunk_index"], candidate["segment_index"])
        if identity in selected_ranges:
            continue
        part = candidate["segment_tokens"]
        text = decode(part)
        if not text.strip():
            continue
        proposed = [*selected, {"role": candidate["role"], "content": text}]
        trial = [system, *proposed, latest]
        if len(encode(serialize(trial))) > active_context_limit:
            continue
        selected = proposed
        selected_ranges.add(identity)
        selected_parent_chunks.add((candidate["message_index"], candidate["chunk_index"]))
        retrieval_tokens += len(part)

    # Model input order must match the original conversation chronology.
    selected_with_positions = []
    for message, identity in zip(selected, sorted(selected_ranges)):
        selected_with_positions.append((identity, message))
    selected_with_positions.sort(key=lambda item: item[0])
    ordered_history = [message for _, message in selected_with_positions]
    prepared = [system, *ordered_history, latest]
    stats = {
        "logicalLimit": logical_limit,
        "logicalTokens": logical_tokens,
        "logicalTruncated": logical_truncated,
        "chunkSize": chunk_size,
        "chunksTotal": len(chunks),
        "chunksSelected": len(selected_parent_chunks),
        "segmentsSelected": len(selected_ranges),
        "retrievalTokens": retrieval_tokens,
    }
    return prepared, stats
