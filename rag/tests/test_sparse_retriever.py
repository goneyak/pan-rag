"""`SparseVectorRetriever` 와 sparse 배선 계약.

**무엇을 재는가 / 무엇을 못 재는가**를 먼저 적는다 (HANDOFF 함정 — 테스트 수를 커버리지로
읽지 않는다). 여기서 보는 것은 **계약**이다:

  ● 행 순서 계약이 깨지면 터진다
  ● 질의 sparse 가 없으면 터진다 (조용히 빈 순위를 내지 않는다)
  ● 점수가 "공통 토큰 weight 곱의 합" 이다
  ● 스펙이 질의 표현 요구를 옳게 답한다
  ● `hybrid_sparse` 가 체인 대조를 통과한다

**못 재는 것** — learned sparse 가 검색을 **개선하는지**. 그건 색인을 만들고 골든셋으로
재야 알고, dev 38 의 검출선(±3~5문항)보다 작은 차이면 그때도 못 가른다.
"""
from __future__ import annotations

import pytest

from rag.pipeline.spec import PipelineSpec
from rag.retrievers import SparseVectorRetriever
from rag.schema.embedding import EmbeddingResult


def _meta(n: int) -> list[EmbeddingResult]:
    return [EmbeddingResult(chunk_id=f"c{i}", vector_ref=f"npy://e.npy#{i}",
                            input_hash="h", embedder_id="flag", model_id="BAAI/bge-m3",
                            dimension=1024, cache_key=f"k{i}",
                            extra_refs={"sparse": f"jsonl://sparse_weights.jsonl#{i}"})
            for i in range(n)]


def test_row_count_mismatch_fails_instead_of_silently_misaligning():
    """🔴 **행 수가 다르면 즉시 터진다.** dict 는 차원이 없어 그냥 매칭이 줄어든다 —
    벡터처럼 터져주지 않으므로 여기서 막아야 한다."""
    with pytest.raises(ValueError, match="행 순서 계약"):
        SparseVectorRetriever([{"1": 0.5}], _meta(2))


def test_missing_query_sparse_fails_instead_of_empty_ranking():
    """질의 sparse 가 없으면 **빈 순위가 아니라 에러**다.

    빈 순위를 내면 `HybridRRFRetriever` 가 dense 단독이 되고, 그 결과가
    "learned sparse 가 안 듣는다" 로 읽힌다 — 가장 비싼 오독이다.
    """
    r = SparseVectorRetriever([{"1": 0.5}], _meta(1))
    for bad in ({}, {"query_sparse": None}, {"query_sparse": {}}):
        with pytest.raises(ValueError, match="query_sparse"):
            r.search([], 5, bad)


def test_score_is_sum_of_products_over_shared_tokens():
    """점수 = Σ(공통 토큰) q_w × d_w. **0점 문서는 안 담는다.**"""
    docs = [
        {"10": 0.5, "11": 0.5},    # c0 — 둘 다 겹친다  → 0.5*2 + 0.5*4 = 3.0
        {"10": 1.0},               # c1 — 하나만        → 1.0*2 = 2.0
        {"99": 9.9},               # c2 — 겹치는 토큰 없음 → 담지 않는다
    ]
    r = SparseVectorRetriever(docs, _meta(3))
    res = r.search([], 10, {"query_sparse": {"10": 2.0, "11": 4.0}})
    assert [h.chunk_id for h in res.hits] == ["c0", "c1"]
    assert res.hits[0].score == pytest.approx(3.0)
    assert res.hits[1].score == pytest.approx(2.0)
    assert res.hits[0].score_breakdown == {"sparse": 3.0}
    assert res.stage_counts["sparse_k"] == 2 and res.stage_counts["dense_k"] is None


def test_rank_is_dense_and_starts_at_one():
    r = SparseVectorRetriever([{"1": 1.0}, {"1": 2.0}, {"1": 3.0}], _meta(3))
    res = r.search([], 2, {"query_sparse": {"1": 1.0}})
    assert [h.rank for h in res.hits] == [1, 2]
    assert [h.chunk_id for h in res.hits] == ["c2", "c1"]   # 점수 내림차순


@pytest.mark.parametrize("retriever,dense,sparse", [
    ("dense", True, False),
    ("bm25", False, False),           # BM25 는 자기가 토큰화한다 — 질의 sparse 가 아니다
    ("hybrid", True, False),
    ("sparse_vec", False, True),      # dense 벡터를 안 만든다
    ("hybrid_sparse", True, True),
])
def test_spec_answers_which_query_representations_are_needed(retriever, dense, sparse):
    """🔴 **이 판단의 정본은 스펙이다.** `runner` 가 `if retriever == "bm25"` 로 갖고 있으면
    검색기가 늘 때마다 그 조건문을 같이 고쳐야 하고, 빠뜨리면 조용히 틀린다."""
    sp = PipelineSpec(retriever=retriever)
    assert sp.needs_dense_query() is dense
    assert sp.needs_sparse_query() is sparse


def test_stage_order_distinguishes_two_hybrids():
    """`hybrid` 와 `hybrid_sparse` 는 **다른 단계 이름**이어야 한다 —
    같으면 회귀 검사가 서로 다른 구성을 같은 것으로 본다 (D-052 의 label 사고와 같은 뿌리)."""
    a = PipelineSpec(retriever="hybrid").stage_order()
    b = PipelineSpec(retriever="hybrid_sparse").stage_order()
    assert "retrieve:hybrid" in a and "retrieve:hybrid_sparse" not in a
    assert "retrieve:hybrid_sparse" in b and "retrieve:hybrid" not in b
    assert PipelineSpec(retriever="hybrid_sparse").label().startswith("hybrid_sparse")
