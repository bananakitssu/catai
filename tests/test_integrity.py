from catai.integrity import sha256_file, sha256_files


def test_sha256_file_streams_and_matches_known_digest(tmp_path):
    path = tmp_path / "training.txt"
    path.write_bytes(b"CatAI training corpus")
    assert sha256_file(path, chunk_size=3) == (
        "d50c90d934e787fbc9c9a0e7f59a1025d13f6dbe86dd5240501051b9a0199fa1"
    )


def test_sha256_files_returns_stable_absolute_path_keys(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text('{"messages":[]}\\n', encoding="utf-8")
    second.write_text('{"messages":[1]}\\n', encoding="utf-8")

    fingerprints = sha256_files([first, second])

    assert list(fingerprints) == [str(first.resolve()), str(second.resolve())]
    assert len(set(fingerprints.values())) == 2
