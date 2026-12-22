#!/usr/bin/env python3
"""Merge CatAI's authored instruction and catgirl personality SFT datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from catai.chat_dataset import load_chat_dataset


def _conversation_digest(record: dict) -> str:
    messages = record.get("messages", [])
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def merge_datasets(instruction_path: Path, catgirl_path: Path, output_path: Path) -> tuple[int, int, int]:
    # Validate both inputs with the exact loader used by SFT before merging.
    instruction_examples = load_chat_dataset(instruction_path)
    catgirl_examples = load_chat_dataset(catgirl_path)
    del instruction_examples, catgirl_examples

    seen: set[str] = set()
    merged: list[str] = []
    counts = {"instruction": 0, "catgirl": 0}

    for source_name, source_path in (
        ("instruction", instruction_path),
        ("catgirl", catgirl_path),
    ):
        for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            digest = _conversation_digest(record)
            if digest in seen:
                continue
            seen.add(digest)
            merged.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            counts[source_name] += 1

    if not counts["catgirl"]:
        raise ValueError("catgirl dataset contributed no unique conversations")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(merged) + "\n", encoding="utf-8")
    return counts["instruction"], counts["catgirl"], len(merged)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", type=Path, default=ROOT / "data/instruction_chat.jsonl")
    parser.add_argument("--catgirl", type=Path, default=ROOT / "data/catgirl.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/combined_personality_chat.jsonl")
    args = parser.parse_args()

    instruction_count, catgirl_count, total = merge_datasets(
        args.instruction, args.catgirl, args.output
    )
    print(
        f"personality SFT merge: {instruction_count:,} instruction + "
        f"{catgirl_count:,} unique CatAI personality = {total:,} conversations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
