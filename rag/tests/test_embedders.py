"""임베더 어댑터 계약.

**의존성 없이 검증할 수 있는 부분만 여기 있다** — 실제 임베딩은 torch·Ollama 가 필요해서
`runners/embed_run.py` 와 수동 검증이 맡는다. 여기서 재는 것은 **계약과 격리**다.
"""

from __future__ import annotations

import pytest

from rag.embedders import (EmbedderError, FlagEmbedder, OllamaEmbedder,
                           SentenceTransformersEmbedder)
from rag.embedders.capability import Representation
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure, content_hash
from rag.schema.element import ElementType, Lane

ALL = (OllamaEmbedder, SentenceTransformersEmbedder, FlagEmbedder)


def mk(cid: str, text: str, *, raw: str | None = "") -> Chunk:
    return Chunk(
        chunk_id=cid, document_id="d", content=text,
        content_raw=text if raw == "" else raw,
        element_type=ElementType.PARAGRAPH, lane=Lane.PROSE, chunker_id="flow",
        span=Span(page_start=1, page_end=1),
        token_measure=TokenMeasure(value=5, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79),
        char_count=len(text), content_raw_hash=content_hash(text),
        lineage=Lineage(raw_document_id="d", parsed_ids=["p"], element_ids=[cid]))


# ── 격리 — 🔴 이게 성립해야 나머지가 의미 있다 ──────────────────────────
def test_missing_dependency_does_not_break_other_adapters():
    """torch 가 없어도 **Ollama 는 멀쩡해야 한다.**

    모듈 최상단에서 import 하면 `rag.embedders` 패키지 전체가 죽는다 —
    그러면 의존성 하나 때문에 쓸 수 있는 어댑터까지 못 쓰게 된다.
    """
    from rag import registry
    registry.load_builtins()
    assert set(registry.available("embedder")["embedder"]) >= {
        "ollama", "sentence_transformers", "flag"}
    assert OllamaEmbedder.capability().unavailable_reason is None


def test_capability_reports_why_not_available():
    """**"미구현" 과 "설치 안 됨" 은 다르다.** 사유가 남아야 dry-run 이 구분한다."""
    for cls in ALL:
        cap = cls.capability()
        assert cap.runtime_id
        if cap.unavailable_reason is not None:
            assert "미설치" in cap.unavailable_reason


def test_only_flag_offers_three_representations():
    """🔴 **같은 bge-m3 라도 런타임이 다르면 얻는 게 다르다** (실측)."""
    assert OllamaEmbedder.capability().representations == (Representation.DENSE,)
    assert set(FlagEmbedder.capability().representations) == {
        Representation.DENSE, Representation.SPARSE, Representation.COLBERT}


# ── 입력 경로 — 어댑터가 달라도 같아야 한다 ─────────────────────────────
@pytest.mark.parametrize("cls", ALL)
def test_source_and_prefix_are_shared_logic(cls):
    """입력 만들기를 어댑터마다 다시 쓰면 **prefix 를 한쪽에만 붙이는 실수**가 난다."""
    e = cls.__new__(cls)
    c = mk("c1", "본문", raw="원문")
    assert e._source_text(c, {"input_source": "content"}) == "본문"
    assert e._source_text(c, {"input_source": "content_raw"}) == "원문"
    assert e._transform("본문", {"document_prefix": "passage: "}) == "passage: 본문"


@pytest.mark.parametrize("cls", ALL)
def test_content_raw_missing_fails_instead_of_falling_back(cls):
    """🔴 폴백은 조용한 오류의 통로다 — refiner 에서 이미 배운 것."""
    e = cls.__new__(cls)
    with pytest.raises(EmbedderError):
        e._source_text(mk("c1", "본문", raw=None), {"input_source": "content_raw"})


@pytest.mark.parametrize("cls", ALL)
def test_unknown_input_source_fails(cls):
    e = cls.__new__(cls)
    with pytest.raises(EmbedderError):
        e._source_text(mk("c1", "본문"), {"input_source": "summary"})


# ── 캐시 키 — D-014 ② · D-023 ──────────────────────────────────────────
def test_cache_key_ignores_provenance_only_fields():
    """🔴 `run_id` 가 달라도 **같은 문자열을 같은 모델에 넣으면 같은 벡터**다."""
    e = OllamaEmbedder.__new__(OllamaEmbedder)
    base = {"input_source": "content", "document_prefix": ""}
    a = e._cache_key("hash1", {**base, "run_id": "r01"}, "dig")
    b = e._cache_key("hash1", {**base, "run_id": "r02"}, "dig")
    assert a == b


def test_cache_key_changes_with_prefix_and_source():
    """반대로 **입력이 바뀌면 반드시 달라야** 한다 — 안 그러면 옛 벡터가 재사용된다."""
    e = OllamaEmbedder.__new__(OllamaEmbedder)
    a = e._cache_key("h", {"input_source": "content", "document_prefix": ""}, "dig")
    b = e._cache_key("h", {"input_source": "content", "document_prefix": "passage: "}, "dig")
    c = e._cache_key("h", {"input_source": "content_raw", "document_prefix": ""}, "dig")
    d = e._cache_key("h", {"input_source": "content", "document_prefix": ""}, "other-dig")
    assert len({a, b, c, d}) == 4


def test_input_hash_is_of_the_transformed_string():
    """캐시 기준은 `content_raw_hash` 가 아니라 **모델에 실제로 보낸 문자열**이다."""
    e = OllamaEmbedder.__new__(OllamaEmbedder)
    plain = e._make_input_hash(e._transform("본문", {}))
    prefixed = e._make_input_hash(e._transform("본문", {"document_prefix": "passage: "}))
    assert plain != prefixed


# ── 검색 호환성 관문 (D-023 · 첫 retrieval) ─────────────────────────────
def _em(chunk_id="c1", **kw):
    from rag.schema.embedding import EmbeddingResult
    base = dict(chunk_id=chunk_id, vector_ref="npy://e.npy#0", input_hash="h",
                input_source="content", document_prefix="",
                embedder_id="ollama", embedder_version="1",
                model_id="bge-m3:latest", model_digest="dig", dimension=1024,
                cache_key="ck", l2_norm=1.0, normalized=True)
    return EmbeddingResult(**{**base, **kw})


def test_retrieval_blocks_different_embedding_space():
    """🔴 **차원이 같아도 공간이 다를 수 있다** — bge-m3 와 KURE 는 둘 다 1024 다.
    그대로 내적하면 점수는 그럴듯하고 결과는 쓰레기다."""
    from rag.retrievers import DenseExactRetriever, IncompatibleArtifact
    docs = [_em()]
    with pytest.raises(IncompatibleArtifact, match="다른 공간"):
        DenseExactRetriever.check_compatible(
            docs, {"model_digest": "other", "dimension": 1024, "embedder_id": "ollama"})
    with pytest.raises(IncompatibleArtifact, match="다른 공간"):
        DenseExactRetriever.check_compatible(   # Matryoshka 절단이 섞인 경우
            docs, {"model_digest": "dig", "dimension": 128, "embedder_id": "ollama"})
    with pytest.raises(IncompatibleArtifact, match="다른 공간"):
        DenseExactRetriever.check_compatible(   # 같은 모델, 다른 런타임
            docs, {"model_digest": "dig", "dimension": 1024, "embedder_id": "flag"})


def test_retrieval_blocks_mixed_artifact():
    """artifact **안에서** 섞여 있으면 어느 것과도 비교할 수 없다."""
    from rag.retrievers import DenseExactRetriever, IncompatibleArtifact
    mixed = [_em("c1"), _em("c2", document_prefix="passage: ")]
    with pytest.raises(IncompatibleArtifact, match="섞여 있다"):
        DenseExactRetriever.check_compatible(mixed, {})


def test_metric_resolution_respects_normalization():
    """**"dense 는 항상 정규화" 를 가정하지 않는다.**"""
    from rag.retrievers import DenseExactRetriever as R
    assert R.resolve_metric("cosine", True) == "dot"      # 같은 값인데 싸다
    assert R.resolve_metric("cosine", False) == "cosine"  # 실제로 나눠야 한다
    assert R.resolve_metric("cosine", None) == "cosine"   # 모르면 안전한 쪽
    assert R.resolve_metric("dot", True) == "dot"


def test_cache_key_and_gate_see_precision():
    """🔴 **같은 모델명·같은 digest 라도 정밀도가 다르면 다른 벡터다.**
    Ollama qwen3(Q8) vs Databricks qwen3(원본)이 그 예다."""
    e = OllamaEmbedder.__new__(OllamaEmbedder)
    base = {"input_source": "content", "document_prefix": ""}
    assert e._cache_key("h", base, "dig", "F16") != e._cache_key("h", base, "dig", "Q8_0")


def test_gate_reports_what_it_could_not_check():
    """**모르면 조용히 통과시키지 않는다** — digest 가 None 이면 같은 이름 다른 양자화를
    구분할 수 없고, 그 사실이 진단에 남아야 한다."""
    from rag.retrievers import DenseExactRetriever
    docs = [_em(model_digest=None, precision=None)]
    diag = DenseExactRetriever.check_compatible(
        docs, {"dimension": 1024, "embedder_id": "ollama"})
    assert set(diag["compatibility_unchecked"]) == {"model_digest", "precision"}

    full = DenseExactRetriever.check_compatible(
        [_em(precision="F16")],
        {"model_digest": "dig", "precision": "F16", "dimension": 1024,
         "embedder_id": "ollama"})
    assert full["compatibility_unchecked"] == []


def test_gate_blocks_precision_mismatch():
    from rag.retrievers import DenseExactRetriever, IncompatibleArtifact
    with pytest.raises(IncompatibleArtifact, match="다른 공간"):
        DenseExactRetriever.check_compatible(
            [_em(precision="F16")],
            {"model_digest": "dig", "precision": "Q8_0", "dimension": 1024,
             "embedder_id": "ollama"})
