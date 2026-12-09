"""P13: immutable run pairs and explicit comparison inputs.

Hashes bind observed inputs/outputs, not authenticity or deterministic live models.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np

from rag.paths import PROJECT_ROOT

SCHEME = "run-evidence-v1"


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def object_digest(value) -> str:
    return digest(canonical(value))


def models_digest(items) -> str:
    return object_digest([item.model_dump(mode="json") for item in items])


def inputs_record(chunks, vectors, metadata, sparse=None):
    # Preserve actual retrieval order; tie-breaking can depend on order.
    dense = None
    if vectors is not None:
        a = np.ascontiguousarray(vectors)
        dense = {"shape": list(a.shape), "dtype": a.dtype.str,
                 "sha256": digest(a.tobytes())}
    return {"chunk_ids": object_digest(list(chunks)),
            "chunks": models_digest(chunks.values()),
            "dense": dense,
            "embedding_metadata": models_digest(metadata) if metadata is not None else None,
            "sparse": object_digest(sparse) if sparse is not None else None}


def runtime_record():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, check=True,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    packages = {}
    for name in ("numpy", "pydantic", "pyyaml", "torch", "FlagEmbedding", "sentence-transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "tracked_dirty": bool(status) if status is not None else None,
            "lock_sha256": digest((PROJECT_ROOT / "uv.lock").read_bytes()),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "packages": packages}


def assert_new_run(path: Path, suffix=".spec.json"):
    side = Path(str(path) + suffix)
    if path.exists() or path.is_symlink() or side.exists() or side.is_symlink():
        raise FileExistsError("existing or incomplete run; choose a new --out file (no append)")
    return side


def _unique_rows(rows):
    ids = [r.get("case_id") for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("missing or duplicate result case ID")
    return ids


def publish_run(path: Path, rows, sidecar, *, suffix=".spec.json"):
    """Publish sidecar first and data last, without replacing existing files.

    Same-filesystem hard links are exclusive and atomic individually. A crash
    can leave an orphan sidecar, which is deliberately not reused.
    """
    side = assert_new_run(path, suffix)
    rows = list(rows)
    ids = _unique_rows(rows)
    raw = b"".join(canonical(row) + b"\n" for row in rows)
    payload = dict(sidecar)
    payload["_run_evidence"] = {"scheme": SCHEME, "rows_sha256": digest(raw),
                                 "case_ids": ids, "row_count": len(rows),
                                 "sidecar_sha256": object_digest(sidecar)}
    side_raw = canonical(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".run-staging-", dir=path.parent) as stage:
        a, b = Path(stage) / "rows", Path(stage) / "side"
        a.write_bytes(raw)
        b.write_bytes(side_raw)
        os.link(b, side)
        try:
            os.link(a, path)
        except BaseException:
            # The only sidecar removed is the one this invocation created.
            if side.exists() and os.path.samefile(side, b):
                side.unlink()
            raise
    return payload


def read_run(path: Path, *, suffix=".spec.json"):
    side = Path(str(path) + suffix)
    if not side.is_file():
        raise ValueError("run sidecar missing; historical run is not certified")
    payload = json.loads(side.read_bytes())
    seal = payload.get("_run_evidence")
    if not isinstance(seal, dict) or seal.get("scheme") != SCHEME:
        raise ValueError("unsealed historical run; comparison not certified")
    if object_digest({k:v for k,v in payload.items() if k != "_run_evidence"}) != seal.get("sidecar_sha256"):
        raise ValueError("run sidecar digest mismatch")
    raw = path.read_bytes()
    if digest(raw) != seal.get("rows_sha256"):
        raise ValueError("run rows digest mismatch")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = _unique_rows(rows)
    if ids != seal.get("case_ids") or len(rows) != seal.get("row_count"):
        raise ValueError("run row inventory mismatch")
    return {row["case_id"]:row for row in rows}, payload


def comparison_key(side):
    key = side.get("_comparison")
    required = {"evaluator_version", "golden_sha256", "selected_cases_sha256", "split",
                "min_status", "top_k", "pass_at", "population_policy", "inputs"}
    if not isinstance(key, dict) or set(key) != required or any(v is None for v in key.values()):
        raise ValueError("comparison provenance missing or incomplete")
    return key


def require_comparable(a, b, *, same_recipe=False):
    ka, kb = comparison_key(a), comparison_key(b)
    mismatch = sorted(k for k in ka if ka[k] != kb[k])
    if mismatch:
        raise ValueError("incompatible comparison inputs: " + ", ".join(mismatch))
    if not a.get("_resolved", {}).get("retrieval_hash") or not b.get("_resolved", {}).get("retrieval_hash"):
        raise ValueError("retrieval identity missing")
    if same_recipe and (a.get("_resolved", {}).get("retrieval_hash") != b.get("_resolved", {}).get("retrieval_hash")
                        or not a.get("_resolved", {}).get("retrieval_hash")):
        raise ValueError("retrieval configuration differs; not a same-recipe regression")


def validate_eval_rows(rows, side):
    from rag.evaluation.retrieval import CaseResult, RunResult
    key = comparison_key(side)
    if not rows:
        raise ValueError("empty evaluation cohort")
    cases = [CaseResult.model_validate(r) for r in rows.values()]
    for c in cases:
        if c.status not in ("pass", "fail", "skipped"):
            raise ValueError("unknown evaluation case status")
        if (c.status == "skipped") != (c.gold_count == 0):
            raise ValueError("invalid unscored evaluation case")
        if c.evaluator_version != key["evaluator_version"] or c.population_policy != key["population_policy"]:
            raise ValueError("evaluation row identity disagrees with sidecar")
        if c.candidate_ids_sha256 != side["_candidate_population"]["candidate_ids_sha256"]:
            raise ValueError("evaluation row population disagrees with sidecar")
        if any(not np.isfinite(v) or v < 0 or v > 1 for v in c.recall_at.values()):
            raise ValueError("invalid recall value")
    if not any(c.status != "skipped" for c in cases):
        raise ValueError("no scorable retrieval cases")
    if RunResult(cases=cases, top_k=key["top_k"]).summary() != side.get("_metrics"):
        raise ValueError("evaluation metrics disagree with rows")
    return cases


def read_evaluation(path):
    rows, side = read_run(path)
    validate_eval_rows(rows, side)
    return rows, side


def delivered_record(pkg):
    return [{"chunk_id": c.chunk_id, "rank": c.rank, "chars": len(c.content),
             "sha256": digest(c.content.encode("utf-8"))} for c in pkg.delivered]


def replay_delivered(row, chunks):
    """Recover only the transmitted prefix with original rank; never guess a legacy trace."""
    from rag.generators.base import ContextChunk
    records = row.get("raw_meta", {}).get("delivered_fragments")
    if not isinstance(records, list):
        raise ValueError("legacy answer has no exact delivered context evidence")
    result = []
    for item in records:
        cid, rank, chars = item["chunk_id"], item["rank"], item["chars"]
        if cid not in chunks or type(rank) is not int or rank < 1 or type(chars) is not int or chars < 1:
            raise ValueError("invalid delivered context reference")
        c = chunks[cid]
        body = c.content[:chars]
        if len(body) != chars or digest(body.encode("utf-8")) != item["sha256"]:
            raise ValueError("delivered context content drift")
        result.append(ContextChunk(chunk_id=cid, rank=rank, content=body, edition=c.edition,
                                   lane=c.lane.value, span=c.span))
    if [c.chunk_id for c in result] != row["context_ids"] or len({c.rank for c in result}) != len(result):
        raise ValueError("delivered context inventory mismatch")
    return result
