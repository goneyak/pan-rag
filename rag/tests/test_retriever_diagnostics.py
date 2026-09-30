"""검색 층의 **침묵**을 잰다 — 결과가 맞나가 아니라 *"안 쟀다는 것이 남나"* 다.

이 층의 가장 비싼 실패는 틀린 순위가 아니라 **그럴듯한 순위**다.
다른 임베딩 공간의 벡터를 내적해도 점수는 0~1 사이로 멀쩡하게 나온다.
그래서 여기가 재는 것은 순위가 아니라 **기록**이다.
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.retrievers.base import IncompatibleArtifact
from rag.retrievers.bm25 import BM25Retriever
from rag.retrievers.dense_exact import DenseExactRetriever
from rag.retrievers.hybrid import HybridRRFRetriever
from rag.schema.embedding import EmbeddingResult


def meta(i: int, *, digest: str = "sha:AAA", eid: str = "ollama") -> EmbeddingResult:
    return EmbeddingResult(
        chunk_id=f"c{i}", vector_ref=f"mem://v#{i}", input_hash="h", cache_key=f"k{i}",
        input_source="content", document_prefix="", embedder_id=eid,
        embedder_version="1", model_id="bge-m3:latest", model_digest=digest,
        precision="fp32", dimension=4, normalized=True)


@pytest.fixture
def retriever():
    return DenseExactRetriever(np.eye(4, dtype="float32"), [meta(i) for i in range(4)])


#: 문서와 **다른 공간**에서 나온 질의 — 차원만 같다
ALIEN = {"model_digest": "sha:ZZZ", "embedder_id": "flag",
         "precision": "fp32", "dimension": 4}
SAME = {"model_digest": "sha:AAA", "embedder_id": "ollama",
        "precision": "fp32", "dimension": 4}


def test_search_without_query_meta_records_that_nothing_was_checked(retriever):
    """🔴 **실증된 침묵** `[2026-09-17]` — 관문은 `search()` 안에서 안 불린다.
    호출부가 빠뜨리면 예외도 경고도 없고 **점수는 멀쩡해 보였다.**
    강제하지는 않되, *"안 쟀다"* 는 반드시 남는다."""
    res = retriever.search([1.0, 0, 0, 0], 2, {})
    assert res.hits                                          # 결과는 나온다
    assert res.diagnostics["compatibility_checked"] is False  # 🔴 안 쟀다고 남는다


def test_search_with_query_meta_blocks_a_different_embedding_space(retriever):
    """질의 메타를 주면 **여기서 막힌다.** 차원이 같아도 공간이 다르면 결과는 쓰레기다."""
    with pytest.raises(IncompatibleArtifact, match="다른 공간"):
        retriever.search([1.0, 0, 0, 0], 2, {"query_meta": ALIEN})


def test_passing_check_is_distinguishable_from_not_checking(retriever):
    """🔴 요점 — *"검사하고 통과"* 와 *"검사 안 함"* 이 **같은 `{}`** 로 보이면 안 된다."""
    ok = retriever.search([1.0, 0, 0, 0], 2, {"query_meta": SAME})
    skipped = retriever.search([1.0, 0, 0, 0], 2, {})
    assert ok.diagnostics["compatibility_checked"] is True
    assert skipped.diagnostics["compatibility_checked"] is False
    assert ok.diagnostics["compatibility_unchecked"] == []   # 못 잰 항목도 없다


def test_corpus_derived_tuning_values_are_recorded(retriever):
    """🔴 `candidate_k=100` 은 **앞 코퍼스 골든셋 유래**다("gold 15/17 이 top-70 안").
    생성자 기본값이라 배선이 안 넘기면 조용히 상속되는데, 런 기록에 안 남으면
    **어떤 값으로 돈 결과인지 사후에 알 수 없다.**"""
    bm25 = BM25Retriever({}, k1=1.2, b=0.75)
    hybrid = HybridRRFRetriever(retriever, bm25, k=60, candidate_k=100)
    # ▲ BM25 는 `query_text` 를 요구한다 — 없으면 **터진다**(조용한 빈 결과를 안 낸다)
    res = hybrid.search([1.0, 0, 0, 0], 2, {"query_text": "질의"})
    params = res.diagnostics["retriever_params"]["hybrid_rrf"]
    assert params == {"rrf_k": 60, "candidate_k": 100}


def test_wrapper_does_not_erase_the_inner_verdict(retriever):
    """🔴 **실증된 거짓 음성** `[2026-09-17]` — 내부가 관문을 **돌려서 통과**했는데
    래퍼가 `config` 만 보고 진단을 새로 만들어 겉에서는 `False` 로 보였다.
    침묵보다 나쁘다 — "안 쟀다" 가 아니라 **쟀는데 안 쟀다고 말한다.**

    ▲ 이 테스트의 첫 판은 `"compatibility_checked" in diagnostics` 만 봐서
    **잘못된 이유로 통과했다.** 래퍼가 자기 기본값 `False` 를 넣은 것을 판정으로 읽었다.
    ⇒ 키의 존재가 아니라 **값**을 본다.
    """
    bm25 = BM25Retriever({}, k1=1.2, b=0.75)
    hybrid = HybridRRFRetriever(retriever, bm25, candidate_k=4)
    cfg = {"query_text": "질의", "query_meta": SAME}

    inner = retriever.search([1.0, 0, 0, 0], 2, cfg)
    outer = hybrid.search([1.0, 0, 0, 0], 2, cfg)
    assert inner.diagnostics["compatibility_checked"] is True
    assert outer.diagnostics["compatibility_checked"] is True    # 🔴 덮이지 않는다
    # 내부 부품의 튜닝값도 살아 있어야 한다 — 래퍼가 자기 것만 남기면 재현이 안 된다
    assert "bm25" in outer.diagnostics["retriever_params"]


def test_wrapper_keeps_unchecked_as_unchecked(retriever):
    """반대 방향 — 내부가 **안 쟀으면** 래퍼도 안 쟀다고 해야 한다.
    `or` 로 합치므로 아무도 안 쟀을 때만 `False` 다."""
    bm25 = BM25Retriever({}, k1=1.2, b=0.75)
    hybrid = HybridRRFRetriever(retriever, bm25, candidate_k=4)
    res = hybrid.search([1.0, 0, 0, 0], 2, {"query_text": "질의"})
    assert res.diagnostics["compatibility_checked"] is False
