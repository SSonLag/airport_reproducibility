"""Immutable provenance and hashing helpers for the OLinear integration."""

from __future__ import annotations

import hashlib
from pathlib import Path


OLINEAR_REPOSITORY = "jackyue1994/OLinear"
OLINEAR_COMMIT = "f168e01a3e0e316ad98330b5e77afed1f77b0af5"
OLINEAR_SOURCE = {
    "repository": OLINEAR_REPOSITORY,
    "commit": OLINEAR_COMMIT,
}


def sha256_file(path: Path) -> str:
    """Return a streaming SHA256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

