"""P10: actual composition with synthetic vectors and stub model only."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rag.paths import PROJECT_ROOT
from rag.pipeline.spec import PipelineSpec
from rag.pipeline.resolved import resolve
from rag.pipeline.support import validate_execution
from rag.pipeline.runner import QueryPipeline
from rag.schema.embedding import EmbeddingResult
from rag.retrievers import RerankedRetriever
from rag import registry

sys.path.insert(0, str(PROJECT_ROOT / "runners"))
from wiring import build_retriever, chain_of, assert_wiring_matches_spec, resolve_recipe


def fixture():
    ids = ["a", "b"]
    meta = [EmbeddingResult(chunk_id=cid, vector_ref=str(i), input_hash="h",
                cache_key=cid, model_id="fake", dimension=2, embedder_id="fake",
                normalized=True) for i, cid in enumerate(ids)]
    chunks = {cid: NS(chunk_id=cid, content=f"orchard {cid}", content_raw=f"orchard {cid}",
                     metadata={}, span=None, facets={}) for cid in ids}
    return np.eye(2, dtype=np.float32), meta, chunks


class StubReranker:
    reranker_id = "stub"
    @classmethod
    def capability(cls):
        return {"available": True}
    def score(self, query, documents):
        assert query == "orchard"
        assert documents == ["orchard a", "orchard b"]
        return [0.1, 0.9]


@pytest.mark.parametrize("kind", ["dense", "bm25", "hybrid", "sparse_vec", "hybrid_sparse"])
def test_real_leaf_wiring_and_execution(kind):
    V, meta, chunks = fixture()
    spec = PipelineSpec(retriever=kind, dedup="off")
    sparse = [{"1": 0.5}, {"1": 1.0}] if spec.needs_sparse_query() else None
    r = build_retriever(spec, V, meta, chunks, sparse=sparse, allow_unchecked=True)
    assert chain_of(r) == [f"retrieve:{kind}"]
    got = r.search([1., 0.] if spec.needs_dense_query() else [], 2,
                   {"query_text": "orchard", "query_sparse": {"1": 1.0}, "metric": "dot"})
    assert {h.chunk_id for h in got.hits} == set(chunks)
    if kind in ("sparse_vec", "hybrid_sparse"):
        assert got.stage_counts["sparse_k"] == 2


def test_real_reranker_changes_order_and_identity(monkeypatch):
    V, meta, chunks = fixture()
    import rag.rerankers
    monkeypatch.setattr(registry, "get", lambda kind, name: StubReranker)
    spec = PipelineSpec(retriever="bm25", reranker="stub", dedup="off", candidate_k=2)
    r = build_retriever(spec, V, meta, chunks, allow_unchecked=True)
    assert chain_of(r) == ["retrieve:bm25", "rerank:stub"]
    result = r.search([], 2, {"query_text": "orchard"})
    assert [h.chunk_id for h in result.hits] == ["b", "a"]
    with pytest.raises(ValueError, match="선언과 조립"):
        assert_wiring_matches_spec(spec.model_copy(update={"reranker": "stub-other"}), r)
    with pytest.raises(ValueError, match="identity"):
        build_retriever(spec.model_copy(update={"reranker": "stub-other"}),
                        V, meta, chunks, allow_unchecked=True)


@pytest.mark.parametrize("strict", [True, False])
def test_unavailable_reranker_never_falls_back(monkeypatch, strict):
    V, meta, chunks = fixture()
    import rag.rerankers
    class Missing(StubReranker):
        @classmethod
        def capability(cls):
            return {"available": False, "reason": "fixture unavailable"}
    monkeypatch.setattr(registry, "get", lambda kind, name: Missing)
    with pytest.raises(SystemExit, match="fixture unavailable"):
        build_retriever(PipelineSpec(retriever="bm25", reranker="stub"), V, meta, chunks,
                        strict=strict, allow_unchecked=True)


@pytest.mark.parametrize("scores", [[1.], [1., 2., 3.], [float("nan"), 1.], [1., float("inf")]])
def test_reranker_output_contract(scores):
    V, meta, chunks = fixture()
    base = build_retriever(PipelineSpec(retriever="bm25", dedup="off"),
                           V, meta, chunks, allow_unchecked=True)
    r = RerankedRetriever(base, NS(score=lambda q, docs: scores), chunks)
    with pytest.raises(ValueError, match="one finite score"):
        r.search([], 2, {"query_text": "orchard"})


@pytest.mark.parametrize("override,runner,match", [
    ({"retriever": "sparse_vec"}, "query", "not wired"),
    ({"retriever": "hybrid_sparse"}, "answer", "not wired"),
    ({"retriever": "sparse_vec"}, "eval", "declared sparse"),
    ({"embedding.representations": ["dense", "colbert"]}, "embed", "representations"),
    ({"embedding.representations": ["dense", "dense"]}, "embed", "representations"),
    ({"embedding.representations": ["sparse"]}, "embed", "representations"),
    ({"embedding.representations": ["dense", "sparse"]}, "embed", "flag:"),
    ({"embedding.normalization": "mystery"}, "embed", "normalization"),
    ({"embedding.normalization": "none"}, "eval", "sentence-transformers"),
    ({"index.metric": "mystery"}, "eval", "metric"),
])
def test_execution_contract_rejects_unwired_settings(override, runner, match):
    rr = resolve("mgmt-slides-v1", overrides=override)
    with pytest.raises(ValueError, match=match):
        validate_execution(rr, runner)


def test_supported_sparse_and_normalization():
    rr = resolve("mgmt-slides-v1", overrides={"embed_model": "flag:BAAI/bge-m3",
        "embedding.representations": ["dense", "sparse"], "retriever": "hybrid_sparse"})
    validate_execution(rr, "eval")
    validate_execution(rr, "embed")
    validate_execution(rr, "exp")
    st = resolve("mgmt-slides-v1", overrides={"embed_model": "example/model",
                                              "embedding.normalization": "none"})
    validate_execution(st, "eval")
    assert st.search_config()["normalization"] == st.embed_config(batch_size=1)["normalization"] == "none"


def test_runner_preflight_precedes_artifact_access():
    with pytest.raises(SystemExit, match="not wired"):
        resolve_recipe("mgmt-slides-v1", overrides={"retriever": "hybrid_sparse"},
                       runtime={}, runner="query")


@pytest.mark.parametrize("spec,match", [
    (PipelineSpec(generate=True), "wired generator"),
    (PipelineSpec(retriever="sparse_vec"), "embed_query_sparse"),
])
def test_missing_pipeline_components_fail_at_construction(spec, match, tmp_path):
    def forbidden(*args):
        pytest.fail("component called before support validation")
    with pytest.raises(ValueError, match=match):
        QueryPipeline(spec, root=tmp_path, build_retriever=forbidden,
                      embed_query=forbidden, chunks_by_id={}, search_config={})


def test_missing_sparse_output_never_reaches_retriever(tmp_path):
    spec = PipelineSpec(retriever="sparse_vec")
    def forbidden(*args):
        pytest.fail("retriever reached without sparse representation")
    pipe = QueryPipeline(spec, root=tmp_path, build_retriever=forbidden,
                         embed_query=forbidden, embed_query_sparse=lambda q: None,
                         chunks_by_id={}, search_config={})
    with pytest.raises(ValueError, match="no sparse representation"):
        pipe.run("orchard")
