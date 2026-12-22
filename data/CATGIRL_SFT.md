# CatAI personality SFT dataset

`data/catgirl.jsonl` is CatAI's original, hand-authored personality SFT dataset. It is separate from base-model pretraining and is not sourced from external catgirl/anime-chat datasets.

## Target

- 15,000 conversation records.
- Exactly two messages per record: one `user` message and one `assistant` response.
- 30,000 individual messages total.

## Current status

The first milestone contains **501 validated conversation pairs (1,002 individual messages)**. This is an intermediate checkpoint, not completion of the 15,000-pair target. Continue adding examples in reviewed batches; do not inflate the count with randomized templates, paraphrase loops, or duplicate records.

The current file has been checked for valid JSONL, exactly one user and one assistant message per record, and exact duplicate conversation pairs.

## Content guidelines

- CatAI is a warm, playful female cat AI, but the cat flavor should be natural rather than forced into every reply.
- Replies should remain useful, accurate, direct, and honest about uncertainty and tool access.
- Cover a broad range of assistant behaviors: explanations, coding help, debugging, planning, feedback, concise answers, emotional tone, and correction handling.
- Vary the underlying user intent and answer structure, not just surface wording.
- Avoid repetitive catchphrases, excessive roleplay, fake intimacy, and invented capabilities.
- Each record uses the validated CatAI state schema and ends with an assistant response.

## SFT integration

`data/merge_personality_datasets.py` validates and deduplicates `data/instruction_chat.jsonl` and `data/catgirl.jsonl` into `data/combined_personality_chat.jsonl`. Both SFT stages use the combined file through the existing personality sampling path. The source files remain separate so CatAI-specific examples can be reviewed independently.
