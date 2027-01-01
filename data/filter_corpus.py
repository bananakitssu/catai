#!/usr/bin/env python3
"""Conservatively remove low-quality documents from a CatAI corpus.

The input corpus and its provenance sidecar are never modified. Rejected text is
not written to logs or reports; only aggregate rejection counts are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data.download_corpus import DOCUMENT_EOS_MARKER, _write_document

# These are broad, high-confidence indicators. A document is only rejected for
# adult solicitation when a platform/adult-service reference is paired with a
# promotional call to action; educational or critical discussion is retained.
_ADULT_REFERENCE = re.compile(
    r"\b(?:onlyfans|fansly|adult\s+(?:content|entertainment|site)|"
    r"escort\s+service)\b",
    re.IGNORECASE,
)
_PROMOTIONAL_CTA = re.compile(
    r"\b(?:subscribe|sign\s*up|join\s+now|message\s+me|dm\s+me|"
    r"exclusive\s+content|premium\s+content|book\s+now|click\s+here)\b",
    re.IGNORECASE,
)
_IMAGE_DATA_URI = re.compile(r"data:image/[a-z0-9.+-]+;base64,", re.IGNORECASE)
_LONG_BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{4096,}={0,2}(?![A-Za-z0-9+/])")
_NAV_PATTERNS = (
    re.compile(r"\b(?:accept all cookies|manage cookies|cookie settings)\b", re.I),
    re.compile(r"\b(?:skip to content|back to top|menu toggle)\b", re.I),
    re.compile(r"\b(?:privacy policy|terms of service|all rights reserved)\b", re.I),
    re.compile(r"\b(?:sign in|log in|create an account)\b", re.I),
)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def classify_document(text: str) -> str | None:
    """Return a rejection category, or None when the document should be kept."""
    if _IMAGE_DATA_URI.search(text) or _LONG_BASE64.search(text):
        return "embedded_data"

    if _ADULT_REFERENCE.search(text) and _PROMOTIONAL_CTA.search(text):
        return "adult_solicitation"

    nav_hits = sum(bool(pattern.search(text)) for pattern in _NAV_PATTERNS)
    lines = [line for line in text.splitlines() if line.strip()]
    if nav_hits >= 3 or (len(lines) >= 8 and nav_hits >= 2):
        return "web_navigation"

    if text:
        bad_controls = len(_CONTROL_CHARS.findall(text)) + text.count("\ufffd")
        if bad_controls / len(text) > 0.005:
            return "corrupted_text"

    return None


def _iter_documents(path: Path) -> Iterator[str]:
    """Read EOS-delimited documents without loading the full corpus into memory."""
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if line.strip() == DOCUMENT_EOS_MARKER:
                yield "".join(lines).strip()
                lines.clear()
            else:
                lines.append(line)
        trailing = "".join(lines).strip()
        if trailing:
            yield trailing


def filter_corpus(
    input_path: Path,
    output_path: Path,
    input_provenance: Path,
    output_provenance: Path,
    report_path: Path,
) -> dict[str, object]:
    """Filter a corpus while keeping retained provenance rows in exact lockstep."""
    resolved_inputs = {input_path.resolve(), input_provenance.resolve()}
    if output_path.resolve() in resolved_inputs:
        raise ValueError("output corpus must be different from the input corpus")
    if output_provenance.resolve() in resolved_inputs:
        raise ValueError("output provenance must be different from input files")
    if output_path.resolve() == output_provenance.resolve():
        raise ValueError("output corpus and output provenance must be different files")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_provenance.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    seen: set[str] = set()
    characters_in = characters_out = 0

    with input_provenance.open("r", encoding="utf-8") as provenance_in, \
         output_path.open("w", encoding="utf-8") as corpus_out, \
         output_provenance.open("w", encoding="utf-8") as provenance_out:
        for index, document in enumerate(_iter_documents(input_path), start=1):
            metadata_line = provenance_in.readline()
            if not metadata_line:
                raise ValueError(
                    f"provenance sidecar ended before corpus document {index}"
                )
            metadata = json.loads(metadata_line)
            if not isinstance(metadata, dict):
                raise ValueError(f"invalid provenance record at document {index}")

            counts["documents_seen"] += 1
            characters_in += len(document)
            category = classify_document(document)
            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            if category is None and digest in seen:
                category = "exact_duplicate"
            if category is not None:
                counts[f"rejected_{category}"] += 1
                continue

            seen.add(digest)
            _write_document(corpus_out, document)
            provenance_out.write(
                json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            counts["documents_kept"] += 1
            characters_out += len(document)

        if provenance_in.readline():
            raise ValueError("provenance sidecar contains more records than the corpus")

    report: dict[str, object] = {
        "format": "catai-corpus-filter-report",
        "version": 1,
        "input": str(input_path),
        "output": str(output_path),
        "documents_seen": counts["documents_seen"],
        "documents_kept": counts["documents_kept"],
        "documents_rejected": counts["documents_seen"] - counts["documents_kept"],
        "characters_in": characters_in,
        "characters_out": characters_out,
        "rejections": {
            key.removeprefix("rejected_"): value
            for key, value in sorted(counts.items())
            if key.startswith("rejected_")
        },
        "privacy": "Rejected document text is not included in this report.",
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a quality-filtered CatAI corpus without modifying its source."
    )
    parser.add_argument("--input", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/corpus.filtered.txt"))
    parser.add_argument("--output-provenance", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    provenance = args.provenance or args.input.with_name(
        args.input.name + ".provenance.jsonl"
    )
    output_provenance = args.output_provenance or args.output.with_name(
        args.output.name + ".provenance.jsonl"
    )
    report = args.report or args.output.with_name(args.output.name + ".report.json")
    result = filter_corpus(
        args.input, args.output, provenance, output_provenance, report
    )
    print(
        f"Corpus filter: kept {result['documents_kept']:,}/"
        f"{result['documents_seen']:,} documents; "
        f"rejected {result['documents_rejected']:,}. "
        f"Report: {report}"
    )


if __name__ == "__main__":
    main()
