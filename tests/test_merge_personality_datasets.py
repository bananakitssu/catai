from __future__ import annotations

import json

from catai.chat_dataset import default_state, load_chat_dataset
from data.merge_personality_datasets import merge_datasets


def _record(user: str, assistant: str) -> dict:
    return {
        "state": default_state(),
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _write(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_personality_merge_validates_and_deduplicates(tmp_path):
    instruction = tmp_path / "instruction.jsonl"
    catgirl = tmp_path / "catgirl.jsonl"
    output = tmp_path / "combined.jsonl"

    shared = _record("Hello", "Hello! What can I help with?")
    _write(instruction, [shared, _record("Explain a loop.", "A loop repeats a block of code.")])
    _write(catgirl, [shared, _record("Can you review this?", "Sure. Share the code and expected behavior.")])

    instruction_count, catgirl_count, total = merge_datasets(instruction, catgirl, output)

    assert (instruction_count, catgirl_count, total) == (2, 1, 3)
    assert len(load_chat_dataset(output)) == 3


def test_catgirl_dataset_contains_distinct_user_assistant_pairs():
    path = __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "catgirl.jsonl"
    examples = load_chat_dataset(path)

    assert len(examples) > 0
    user_messages = [example[-2]["content"].strip().casefold() for example in examples]
    assert len(user_messages) == len(set(user_messages))
    assert all(
        len(example) == 3
        and example[-2]["role"] == "user"
        and example[-1]["role"] == "assistant"
        for example in examples
    )
