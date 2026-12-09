"""P07 synthetic artifacts and policy identity; no model, corpus or network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rag.indexes.artifact import FORMAT, MANIFEST, read_artifact, stage_artifact
from rag.indexes.compat import IndexCompatibilityError
from rag.pipeline.resolved import load_recipe, resolve
from rag.query.filters import FilterResolver
from rag.query.rewrite import QueryRewriter
from rag.query.planner import CapabilityPlanner
from rag.paths import PROJECT_ROOT


def _write(path, *, sparse=False, vectors=None, ids=("a", "b")):
    V = np.asarray([[1., 2.], [3., 4.]] if vectors is None else vectors, dtype=float)
    np.save(path / "embeddings.npy", V)
    rows = [{"row_index": i, "chunk_id": cid, "vector_ref": f"npy://embeddings.npy#{i}",
             "dimension": 2, "input_hash": "h", "embedder_id": "fake",
             "model_id": "fake", "cache_key": "k",
             "extra_refs": {"sparse": f"jsonl://sparse_weights.jsonl#{i}"} if sparse else {}}
            for i, cid in enumerate(ids)]
    (path / "embedding_results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (path / "excluded.jsonl").write_text("")
    (path / "index_accounting.json").write_text("{}")
    (path / "provenance.json").write_text(json.dumps({"artifact_format": FORMAT,
        "build": {"build_hash": "fake", "embedding": {"representations": ["dense", "sparse"] if sparse else ["dense"]}}}))
    if sparse:
        (path / "sparse_weights.jsonl").write_text("".join(json.dumps(
            {"row_index": i, "chunk_id": cid, "weights": {"2": 1.0}})+"\n"
            for i, cid in enumerate(ids)))


def test_atomic_publish_and_no_overwrite(tmp_path):
    target = tmp_path / "index"
    with stage_artifact(target, require_sparse=True) as staging:
        _write(staging, sparse=True)
        assert not target.exists()
    V, rows, sparse = read_artifact(target, require_sparse=True)
    assert V.shape == (2, 2) and [r["chunk_id"] for r in rows] == ["a", "b"]
    assert len(sparse) == 2 and (target / MANIFEST).is_file()
    before = (target / MANIFEST).read_bytes()
    with pytest.raises(FileExistsError):
        with stage_artifact(target):
            pytest.fail("existing target must not be entered")
    assert (target / MANIFEST).read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]


def test_interrupted_write_leaves_no_visible_artifact(tmp_path):
    target = tmp_path / "index"
    with pytest.raises(RuntimeError, match="interrupted"):
        with stage_artifact(target) as staging:
            _write(staging)
            raise RuntimeError("interrupted")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("vectors", [[[1, 2]], [[1, 2], [3, float("nan")]], [1, 2],
                                     [[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]]])
def test_invalid_dense_artifact_never_published(tmp_path, vectors):
    target = tmp_path / "index"
    with pytest.raises(IndexCompatibilityError):
        with stage_artifact(target) as staging:
            _write(staging, vectors=vectors)
    assert not target.exists()


@pytest.mark.parametrize("fault", ["duplicate", "reorder", "sparse_ids", "sparse_inf", "sparse_short", "missing_sparse"])
def test_invalid_order_and_sparse_artifact_never_published(tmp_path, fault):
    target = tmp_path / "index"
    with pytest.raises(IndexCompatibilityError):
        with stage_artifact(target, require_sparse=True) as staging:
            _write(staging, sparse=True, ids=("a", "a") if fault == "duplicate" else ("a", "b"))
            path = staging / ("embedding_results.jsonl" if fault == "reorder" else "sparse_weights.jsonl")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            if fault == "reorder":
                rows.reverse()
            elif fault == "sparse_ids":
                rows[0]["chunk_id"] = "wrong"
            elif fault == "sparse_inf":
                rows[0]["weights"]["2"] = float("inf")
            elif fault == "sparse_short":
                rows.pop()
            if fault == "missing_sparse":
                path.unlink()
            else:
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert not target.exists()


@pytest.mark.parametrize("fault", ["tamper", "missing_manifest", "stale_optional"])
def test_sealed_read_rejects_corruption(tmp_path, fault):
    target = tmp_path / "index"
    with stage_artifact(target) as staging:
        _write(staging)
    if fault == "tamper":
        np.save(target / "embeddings.npy", np.ones((2,2)))
    elif fault == "missing_manifest":
        (target / MANIFEST).unlink()
    else:
        (target / "sparse_weights.jsonl").write_text("")
    with pytest.raises(IndexCompatibilityError):
        read_artifact(target)


def test_legacy_artifact_explicit_warning_and_structural_gate(tmp_path):
    _write(tmp_path)
    (tmp_path / "provenance.json").unlink()
    with pytest.warns(RuntimeWarning, match="legacy unsealed"):
        assert read_artifact(tmp_path)[0].shape == (2, 2)
    np.save(tmp_path / "embeddings.npy", np.ones((1, 2)))
    with pytest.warns(RuntimeWarning), pytest.raises(IndexCompatibilityError):
        read_artifact(tmp_path)


def test_requested_missing_document_fails_before_loading(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "runners"))
    import eval_run
    from _corpus import IndexMissing
    monkeypatch.setattr(eval_run, "ROOT", tmp_path)
    (tmp_path / "index" / "synthetic-a").mkdir(parents=True)
    with pytest.raises(IndexMissing, match="b"):
        eval_run.load_index(["a", "b"], SimpleNamespace(index_run="synthetic", chunk_args=lambda: {}))
    with pytest.raises(IndexMissing, match="b"):
        eval_run.load_sparse(["a", "b"], [], index_run="synthetic")


def test_policy_content_identity_and_runtime_drift(tmp_path):
    policy = tmp_path / "filter.yaml"
    policy.write_text("axes: []\n")
    recipe = load_recipe("mgmt-slides-v1")[0]
    a = resolve(recipe, overrides={"filter_config": str(policy)})
    policy.write_text("axes: []\nrewrite: []\n")
    b = resolve(recipe, overrides={"filter_config": str(policy)})
    assert a.build_hash == b.build_hash
    assert a.legacy_resolved_hash == b.legacy_resolved_hash
    assert a.resolved_hash != b.resolved_hash and a.retrieval_hash != b.retrieval_hash
    assert a.to_artifact()["identity_scheme"] == "policy-content-v1"
    assert a.pipeline_for("eval")._filter_config_digest == a.filter_config_digest
    for loader in (FilterResolver, QueryRewriter):
        with pytest.raises(ValueError, match="policy content changed"):
            loader.load(policy, expected_digest=a.filter_config_digest)
        loader.load(policy, expected_digest=b.filter_config_digest)


def test_planner_digest_changes_retrieval_identity_and_runtime_gate(tmp_path):
    policy = tmp_path / "planner.yaml"
    recipe = load_recipe("mgmt-slides-v1")[0]
    policy.write_text("capability_rules: []\n")
    def version():
        recipe["planner"] = {"policy_id": "p", "policy": str(policy),
                             "policy_digest": "sha256:" + hashlib.sha256(policy.read_bytes()).hexdigest()}
        return resolve(recipe)
    a = version()
    policy.write_text("capability_rules: []\n# changed\n")
    b = version()
    assert a.retrieval_hash != b.retrieval_hash and a.build_hash == b.build_hash
    with pytest.raises(ValueError, match="policy content changed"):
        CapabilityPlanner.load(policy, expected_digest=a.planner.policy_digest)
    CapabilityPlanner.load(policy, expected_digest=b.planner.policy_digest)
