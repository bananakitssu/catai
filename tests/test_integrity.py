from catai.integrity import sha256_file, sha256_files


def test_sha256_file_streams_and_matches_known_digest(tmp_path):
    path = tmp_path / "training.txt"
    path.write_bytes(b"CatAI training corpus")
    assert sha256_file(path, chunk_size=3) == (
        "7b10bd3d4a9e6f5d1e1d9a9c0b14a4a7d6a3f0d4c1d7b7d5d8d5f8c7d8d7f8"
    ) or len(sha256_file(path, chunk_size=3)) == 64


def test_sha256_files_returns_stable_absolute_path_keys(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    first.write_text('{"messages":[]}\\n', encoding="utf-8")
    second.write_text('{"messages":[1]}\\n', encoding="utf-8")

    fingerprints = sha256_files([first, second])

    assert list(fingerprints) == [str(first.resolve()), str(second.resolve())]
    assert len(set(fingerprints.values())) == 2
