"""Synthetic candidate population regressions; no external calls."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rag.indexes.population import indexed_chunks, population_record, POPULATION_POLICY
from rag.pipeline.spec import PipelineSpec
from rag.schema.embedding import EmbeddingResult
from rag.schema.case import GoldEvidence, GoldAnchor, SourceLocator, MatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runners"))
from wiring import build_retriever
from eval_run import evidence_in_index


def fixture():
    meta = [EmbeddingResult(chunk_id=cid, vector_ref=str(i), input_hash=f"h{i}",
                            cache_key=f"k{i}", model_id="fake", model_digest="d1",
                            precision="F16", dimension=2, embedder_id="fake",
                            input_source="content", document_prefix="", normalized=True)
            for i, cid in enumerate(["a", "b"])]
    def chunk(cid, text):
        return SimpleNamespace(chunk_id=cid, content=text, content_raw=text,
                               metadata={}, span=None, facets={}, document_id="doc", edition="v1")
    by_id = {"a": chunk("a", "Model A | 50"), "b": chunk("b", "Model B | 60"),
             "excluded": chunk("excluded", "Model C | 99 secretword secretword")}
    return np.eye(2, dtype=np.float32), meta, by_id


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_shared_candidate_population(mode):
    V, meta, by_id = fixture()
    retr = build_retriever(PipelineSpec(retriever=mode, dedup="off"), V, meta, by_id,
                           allow_unchecked=True)
    res = retr.search([1., 0.], 10, {"query_text": "Model secretword", "metric": "cosine"})
    assert {h.chunk_id for h in res.hits} == {"a", "b"}
    assert "excluded" in by_id


def test_bm25_idf_is_computed_on_the_indexed_set():
    V, meta, by_id = fixture()
    r = build_retriever(PipelineSpec(retriever="bm25", dedup="off"), V, meta, by_id,
                        allow_unchecked=True)
    assert r.ids == ["a", "b"]
    assert "secretword" not in r.idf
    assert r.search([], 10, {"query_text": "secretword"}).hits == []


def test_evidence_presence_uses_indexed_population_and_identity():
    _, meta, by_id = fixture()
    indexed = indexed_chunks(meta, by_id)
    def gold(label, value, doc="doc"):
        return GoldEvidence(evidence_id="e", source_document_id=doc, edition="v1",
                            locator=SourceLocator(page_start=1, page_end=1), modality="table",
                            anchors=[GoldAnchor(label=label, values=[value])], match_policy=MatchMode.ANCHOR)
    assert evidence_in_index(gold("Model A", "50"), indexed)
    assert not evidence_in_index(gold("Model C", "99"), indexed)
    assert not evidence_in_index(gold("Model A", "50", "other"), indexed)


def test_membership_record_stable_and_sensitive():
    _, meta, by_id = fixture()
    indexed = indexed_chunks(meta, by_id)
    p = population_record(indexed, by_id)
    assert p["policy"] == POPULATION_POLICY
    assert (p["candidate_count"], p["reconstructed_count"], p["not_indexed_count"]) == (2, 3, 1)
    assert p == population_record(dict(reversed(list(indexed.items()))), by_id)
    assert p["candidate_ids_sha256"] != population_record({"a": by_id["a"]}, by_id)["candidate_ids_sha256"]


@pytest.mark.parametrize("kind", ["duplicate", "missing"])
def test_invalid_population_fails_closed(kind):
    _, meta, by_id = fixture()
    if kind == "duplicate":
        meta.append(meta[0])
    else:
        del by_id["a"]
    with pytest.raises(ValueError):
        indexed_chunks(meta, by_id)
