from __future__ import annotations

import re
from pathlib import Path


WORKFLOW_PATH = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


def _base_training_blocks(workflow: str) -> list[tuple[str, str]]:
    matches = list(re.finditer(r"^  (base_training\d*):\n", workflow, re.MULTILINE))
    blocks = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else workflow.find(
            "  dataset_expansion:\n", match.end()
        )
        if end < 0:
            end = len(workflow)
        blocks.append((match.group(1), workflow[match.start():end]))
    return blocks


def test_hosted_base_training_is_a_32_stage_recovery_chain() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    blocks = _base_training_blocks(workflow)

    expected_names = ["base_training"] + [
        f"base_training{index}" for index in range(2, 33)
    ]
    assert [name for name, _ in blocks] == expected_names

    for index, (name, block) in enumerate(blocks, start=1):
        assert "--vocab-size 2048" in block
        assert "--warmup-fraction 0.03" in block
        assert "--minimum-learning-rate-ratio 0.1" in block
        assert '--epochs "$BASE_EPOCHS"' in block
        assert '--batch-size "$BASE_BATCH_SIZE"' in block
        assert '--sequence-length "$SEQUENCE_LENGTH"' in block
        assert '--max-tokens "$MAX_TOKENS"' in block
        assert "--minimum-tokens-per-parameter 20" in block
        assert "timeout-minutes: 360" in block

        if index == 1:
            assert "needs: [test, extra_sft_data, dataset_expansion]" in block
        else:
            previous_job = "base_training" if index == 2 else f"base_training{index - 1}"
            assert f"needs: [test, {previous_job}]" in block
            previous_artifact = (
                "catai-base-recovery"
                if index == 2
                else f"catai-base-recovery{index - 1}"
            )
            assert f"name: {previous_artifact}" in block

        if index < 32:
            assert "--max-batches-per-run-fraction 0.03125" in block
            output_artifact = (
                "catai-base-recovery"
                if index == 1
                else f"catai-base-recovery{index}"
            )
            assert f"name: {output_artifact}" in block
        else:
            assert "--max-batches-per-run-fraction" not in block
            assert "scripts/evaluate_base.py" in block
            assert "name: catai-base-checkpoint" in block

    assert workflow.count("needs.base_training32.result == 'success'") == 2
    assert workflow.count("needs: [test, base_training32,") == 2


def test_training_dependency_jobs_are_preserved() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")

    required_jobs = (
        "dataset_expansion",
        "corpus_expansion",
        "emotion_go_emotions",
        "emotion_merge",
        "extra_sft_data",
    )
    for job in required_jobs:
        assert re.search(rf"^  {job}:\\n", workflow, re.MULTILINE), job

    first_stage = re.search(
        r"^  base_training:\\n(?P<body>.*?)(?=^  [a-zA-Z0-9_]+:\\n|\\Z)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    assert first_stage is not None
    assert "needs: [test, extra_sft_data, dataset_expansion]" in first_stage.group("body")


def test_hosted_workflow_defaults_to_small_and_trains_on_approved_expansion() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")

    model_options = re.search(
        r"      model_size:\n(?P<body>.*?)(?=\n      publish_model:)",
        workflow,
        re.DOTALL,
    )
    assert model_options is not None
    body = model_options.group("body")
    assert "default: small" in body
    assert 'description: "Hosted CI supports tiny and small.' in body
    assert re.search(r"options:\n\s+- tiny\n\s+- small", body)
    assert "- medium" not in body

    assert "data/expanded_sft_chat.jsonl" in workflow
    assert workflow.count("--expanded-chat-dataset data/expanded_sft_chat.jsonl") == 2
    assert workflow.count("--expanded-chat-ratio 0.15") == 2
    assert workflow.count("--markdown-dataset data/markdown_sft_chat.jsonl") == 2
    assert workflow.count("--markdown-ratio 0.05") == 2
    assert "data/prepare_markdown_sft.py" in workflow
    assert workflow.count("needs.dataset_expansion.result == 'success'") == 2


def test_hosted_base_corpus_budget_is_expanded_and_cache_is_invalidated() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    blocks = _base_training_blocks(workflow)
    expected_arguments = (
        "--target-chars 330000000",
        "--fineweb-edu-chars 50000000",
        "--cosmopedia-chars 33000000",
        "--common-corpus-chars 33000000",
        "--common-corpus-max-documents 2000",
    )

    for name, block in blocks:
        for argument in expected_arguments:
            assert argument in block, f"{name} is missing {argument}"

    expansion = re.search(
        r"^  corpus_expansion:\n(?P<body>.*?)(?=^  [a-zA-Z0-9_]+:\n|\Z)",
        workflow,
        re.MULTILINE | re.DOTALL,
    )
    assert expansion is not None
    for argument in expected_arguments:
        assert argument in expansion.group("body")

    cache_key = "catai-corpus-curated-v7-${{ hashFiles('data/download_corpus.py') }}"
    assert "catai-corpus-curated-v6-" not in workflow
    assert workflow.count(f"key: {cache_key}") >= len(blocks) + 1


def test_hosted_workflow_supports_long_contexts_and_defaults_to_4096() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    sequence_options = re.search(
        r"      sequence_length:\n(?P<body>.*?)(?=\n      max_tokens:)",
        workflow,
        re.DOTALL,
    )
    assert sequence_options is not None
    body = sequence_options.group("body")
    assert re.findall(r'^\s+- "([0-9]+)"$', body, re.MULTILINE) == [
        "512", "1024", "2048", "3072", "4096"
    ]
    assert 'default: "4096"' in body
    assert "inputs.sequence_length || '4096'" in workflow
    assert 'SEQUENCE_LENGTH"] not in {"512", "1024", "2048", "3072", "4096"}' in workflow

    blocks = _base_training_blocks(workflow)
    assert len(blocks) == 32
    for name, block in blocks:
        assert "2048|3072|4096) BASE_BATCH_SIZE=1 ;;" in block, name
        assert '--batch-size "$BASE_BATCH_SIZE"' in block

    assert workflow.count("SFT_BATCH_SIZE:") == 2
    assert workflow.count('--batch-size "$SFT_BATCH_SIZE"') == 2
