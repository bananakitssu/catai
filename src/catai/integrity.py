"""Content fingerprints used to make training recovery reproducible."""

from __future__ import annotations

import hashlib
from pathlib import Path
from collections.abc import Iterable


def sha256_file(path: str | Path, *, chunk_size: int = 1_048_576) -> str:
    """Return a streaming SHA-256 fingerprint without loading a file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Iterable[str | Path]) -> dict[str, str]:
    """Fingerprint a stable, ordered collection of training input files."""
    return {str(Path(path).resolve()): sha256_file(path) for path in paths}
