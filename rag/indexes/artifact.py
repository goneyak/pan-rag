"""P07: immutable, staged index artifacts and structural validation.

New writes are sealed. Unsealed legacy directories are read-only and explicitly
warned about; their structural checks cannot establish historical provenance.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np

from rag.indexes.compat import IndexCompatibilityError
from rag.schema.embedding import EmbeddingResult

MANIFEST = "manifest.json"
FORMAT = "pan-rag-index-v1"
REQUIRED = {"embeddings.npy", "embedding_results.jsonl",
            "excluded.jsonl", "index_accounting.json", "provenance.json"}
OPTIONAL = {"sparse_weights.jsonl"}


def _fail(path, message):
    raise IndexCompatibilityError(f"{path.name}: {message}")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _order(path, rows):
    if any(type(r.get("row_index")) is not int or r["row_index"] != i
           for i, r in enumerate(rows)):
        _fail(path, "row_index must be contiguous in physical file order")
    ids = [r.get("chunk_id") for r in rows]
    if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
        _fail(path, "missing or duplicate chunk_id")
    return ids


def _read(path, *, require_sparse=False):
    rows = _rows(path / "embedding_results.jsonl")
    ids = _order(path, rows)
    V = np.load(path / "embeddings.npy", allow_pickle=False)
    if (V.ndim != 2 or V.shape[0] != len(rows) or not rows or V.shape[1] < 1
            or V.dtype.kind != "f" or not np.isfinite(V).all()):
        _fail(path, "invalid dense shape, dtype, row count or non-finite values")
    for i, row in enumerate(rows):
        EmbeddingResult(**{k: v for k, v in row.items() if k != "row_index"})
        if row.get("l2_norm") is not None and not math.isfinite(row["l2_norm"]):
            _fail(path, "non-finite metadata norm")
        if row.get("dimension") != V.shape[1]:
            _fail(path, "metadata dimension disagrees with vectors")
        if row.get("vector_ref") != f"npy://embeddings.npy#{i}":
            _fail(path, "vector_ref disagrees with row_index")
    sparse_path = path / "sparse_weights.jsonl"
    sparse = None
    refs = [r.get("extra_refs", {}).get("sparse") for r in rows]
    if sparse_path.exists():
        sparse = _rows(sparse_path)
        if _order(path, sparse) != ids:
            _fail(path, "sparse row IDs disagree with dense metadata")
        for i, row in enumerate(sparse):
            weights = row.get("weights")
            if not isinstance(weights, dict) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in weights.values()
            ):
                _fail(path, "invalid or non-finite sparse weights")
            if refs[i] != f"jsonl://sparse_weights.jsonl#{i}":
                _fail(path, "sparse reference disagrees with row_index")
    elif require_sparse or any(refs):
        _fail(path, "requested or referenced sparse artifact missing")
    return V, rows, sparse


def read_artifact(path: Path, *, require_sparse=False):
    """Validate before concatenation, including optional sparse data if present."""
    try:
        prov_path = path / "provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
        manifest_path = path / MANIFEST
        manifest = None
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format") != FORMAT:
                _fail(path, "unknown index manifest format")
            names = {p.name for p in path.iterdir()} - {MANIFEST}
            files = manifest.get("files", {})
            if not REQUIRED <= names or not names <= REQUIRED | OPTIONAL or set(files) != names:
                _fail(path, "manifest file inventory mismatch")
            for name, digest in files.items():
                if not (path / name).is_file() or _digest(path / name) != digest:
                    _fail(path, f"manifest checksum mismatch: {name}")
            if prov.get("artifact_format") != FORMAT:
                _fail(path, "sealed provenance format missing")
            if not isinstance(prov.get("build"), dict) or not prov["build"].get("build_hash"):
                _fail(path, "sealed artifact build provenance missing")
            declared = (prov["build"].get("embedding") or {}).get("representations", [])
            if ("sparse" in declared) != ("sparse_weights.jsonl" in names):
                _fail(path, "sealed sparse file disagrees with declared representations")
        elif "artifact_format" in prov:
            _fail(path, "sealed artifact manifest missing")
        else:
            warnings.warn(f"{path.name}: legacy unsealed artifact; provenance/integrity not certified",
                          RuntimeWarning, stacklevel=2)
        V, rows, sparse = _read(path, require_sparse=require_sparse)
        if manifest is not None and (manifest.get("shape") != list(V.shape)
                                     or manifest.get("rows") != len(rows)
                                     or manifest.get("dtype") != str(V.dtype)):
            _fail(path, "manifest shape/row count/dtype mismatch")
        return V, rows, sparse
    except IndexCompatibilityError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise IndexCompatibilityError(f"{path.name}: invalid index artifact: {exc}") from exc


def seal_artifact(path: Path, *, require_sparse=False):
    V, rows, _ = _read(path, require_sparse=require_sparse)
    names = {p.name for p in path.iterdir()}
    if not REQUIRED <= names or not names <= REQUIRED | OPTIONAL:
        _fail(path, "unexpected or missing staged files")
    manifest = {"format": FORMAT, "rows": len(rows), "shape": list(V.shape),
                "dtype": str(V.dtype), "files": {n: _digest(path / n) for n in sorted(names)}}
    (path / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    read_artifact(path, require_sparse=require_sparse)


@contextmanager
def stage_artifact(target: Path, *, require_sparse=False):
    """Publish one complete directory by same-filesystem rename, never rebuild in place."""
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.parent / f".{target.name}.publish.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    stage = None
    try:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"index artifact already exists: {target}")
        stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
        yield stage
        seal_artifact(stage, require_sparse=require_sparse)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"index artifact already exists: {target}")
        stage.rename(target)
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        os.close(fd)
        lock.unlink()
