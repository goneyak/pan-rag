"""Read and verify the exact policy bytes that will be parsed."""
from __future__ import annotations

import hashlib
from pathlib import Path


def read_policy(path: str | Path, expected_digest: str | None = None) -> str:
    raw = Path(path).read_bytes()
    actual = "sha256:" + hashlib.sha256(raw).hexdigest()
    if expected_digest is not None and actual != expected_digest:
        raise ValueError(f"policy content changed after recipe resolution: {path}")
    return raw.decode("utf-8")
