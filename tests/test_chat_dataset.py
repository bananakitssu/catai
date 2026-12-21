import json

import pytest

from catai.chat_dataset import ALLOWED_ROLES, ASSISTANT_OUTPUT_ROLES, DEFAULT_STATE, load_chat_dataset, validate_messages


def test_validate_messages_accepts_chat_roles():
    messages = validate_messages(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi!"},
        ]
    )

    assert messages[-1] == {"role": "assistant", "content": "Hi!"}


def test_validate_messages_accepts_extended_roles():
    for role in sorted(ALLOWED_ROLES):
        messages = [{"role": role, "content": f"content from {role}"}]
        if role not in ASSISTANT_OUTPUT_ROLES:
            messages.append({"role": "assistant", "content": "follow-up"})

        normalized = validate_messages(messages)
        assert normalized[0]["role"] == role
        assert normalized[-1]["role"] in ASSISTANT_OUTPUT_ROLES


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "user", "content": "Hello"}],
        [{"role": "developer", "content": "Hello"}],
        [{"role": "assistant", "content": ""}],
        [
            {"role": "assistant", "content": "A response"},
            {"role": "user", "content": "A follow-up without a response"},
        ],
    ],
)
def test_validate_messages_rejects_invalid_examples(messages):
    with pytest.raises(ValueError):
        validate_messages(messages)


def test_load_chat_dataset_validates_jsonl(tmp_path):
    dataset = tmp_path / "chat.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "state": DEFAULT_STATE,
                "messages": [
                    {"role": "user", "content": "2 + 2?"},
                    {"role": "assistant", "content": "4"},
                ],
            }
        )
        + "\n"
    )

    examples = load_chat_dataset(dataset)

    assert examples[0][0]["role"] == "system"
    assert "CatAI internal state:" in examples[0][0]["content"]
    assert examples[0][1:] == [
        {"role": "user", "content": "2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]


def test_load_chat_dataset_rejects_invalid_json(tmp_path):
    dataset = tmp_path / "chat.jsonl"
    dataset.write_text("{not-json}\n")

    with pytest.raises(ValueError, match="invalid JSON on line 1"):
        load_chat_dataset(dataset)


def test_load_chat_dataset_excludes_other_named_assistant_transcripts(tmp_path):
    dataset = tmp_path / "mixed-assistant-chat.jsonl"
    records = [
        {
            "state": DEFAULT_STATE,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant:Claude", "content": "I am Claude."},
                {"role": "assistant", "content": "I am CatAI."},
            ],
        },
        {
            "state": DEFAULT_STATE,
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ],
        },
    ]
    dataset.write_text(
        "\\n".join(json.dumps(record) for record in records) + "\\n",
        encoding="utf-8",
    )

    examples = load_chat_dataset(dataset)

    assert len(examples) == 1
    assert examples[0][-1]["content"] == "4"
