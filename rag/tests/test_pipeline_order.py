"""선언(`stage_order()`) ↔ 조립(`wiring`) 순서가 같은지 **고정한다.**

🔴 **왜 이 테스트가 생겼나 — `[리뷰 지적 2026-09-15]`.**
`stage_order()` 는 `soft필터 → dedup → 분해 → MMR` 이라 선언했는데 실제 실행은
`soft필터 → 분해 → MMR → dedup` 이었다. dedup 만 `QueryPipeline.run()` 안에 있었기 때문이다.

**계약 테스트 138건이 이걸 못 잡았다.** 그 테스트들이 전부 스키마·부품 단위였고
**조립 경계를 보는 테스트가 없었다.** 그게 이 파일이다.

▲ 이 테스트는 **무거운 의존성을 안 쓴다** (D-036) — 가짜 검색기로 체인만 만든다.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners"))

from rag.pipeline import PipelineSpec                                    # noqa: E402
from rag.retrievers import (DecomposedRetriever, DedupedRetriever,       # noqa: E402
                           LaneFilteredRetriever,
                            FilteredRetriever, MMRRetriever,
                            RerankedRetriever, RetrieverBase)
from wiring import assert_wiring_matches_spec, chain_of                  # noqa: E402


class _Leaf(RetrieverBase):
    """후보를 만드는 층 자리만 채운다. 실제로 검색하지 않는다."""

    representation = "dense"

    def __init__(self, rid: str) -> None:
        self.retriever_id = rid

    def search(self, query_vector, top_k, config):        # pragma: no cover
        raise NotImplementedError

    @classmethod
    def capability(cls):                                   # pragma: no cover
        return {"available": True}


def _wrap(spec: PipelineSpec):
    """`wiring.build_retriever` 와 **같은 차례로** 감싼다. 부품 생성은 흉내만 낸다."""
    r = _Leaf({"dense": "dense_exact", "bm25": "bm25", "hybrid": "hybrid_rrf"}[spec.retriever])
    if spec.retriever == "hybrid":
        r.dense, r.sparse = _Leaf("dense_exact"), _Leaf("bm25")
    if spec.lane_filter == "exclude":
        r = LaneFilteredRetriever(r, {}, mode="exclude")
    if spec.filter_mode == "hard":
        r = FilteredRetriever(r, None, {}, mode="hard")
    if spec.reranker != "none":
        r = RerankedRetriever.__new__(RerankedRetriever)   # __init__ 이 모델을 부른다
        r.base, r.representation = _wrap_inner(spec), "dense"
        r.reranker = SimpleNamespace(reranker_id=spec.reranker)
    if spec.lane_filter == "soft":
        r = LaneFilteredRetriever(r, {}, mode="soft")
    if spec.filter_mode == "soft":
        r = FilteredRetriever(r, None, {}, mode="soft")
    if spec.dedup != "off":
        r = DedupedRetriever(r, {})
    if spec.decompose:
        r = DecomposedRetriever(r, None, {})
    if spec.mmr:
        r = MMRRetriever(r, {}, similarity=spec.mmr_sim)
    return r


def _wrap_inner(spec: PipelineSpec):
    r = _Leaf({"dense": "dense_exact", "bm25": "bm25", "hybrid": "hybrid_rrf"}[spec.retriever])
    if spec.retriever == "hybrid":
        r.dense, r.sparse = _Leaf("dense_exact"), _Leaf("bm25")
    if spec.lane_filter == "exclude":
        r = LaneFilteredRetriever(r, {}, mode="exclude")
    if spec.filter_mode == "hard":
        r = FilteredRetriever(r, None, {}, mode="hard")
    return r


SPECS = [
    PipelineSpec(retriever="dense"),
    PipelineSpec(retriever="bm25", dedup="exact"),
    PipelineSpec(retriever="hybrid", filter_mode="soft", reranker="rr"),
    PipelineSpec(retriever="hybrid", filter_mode="hard", reranker="rr"),
    # 🔴 채택 구성 — 이게 어긋나면 오늘까지의 모든 수치가 무효다
    PipelineSpec(retriever="hybrid", filter_mode="soft", reranker="rr", decompose=True),
    PipelineSpec(retriever="hybrid", filter_mode="soft", reranker="rr",
                 decompose=True, dedup="exact", mmr=True),
    # 🔴 **EXP-LANE-001 의 3판.** 채택 구성에 lane 축만 얹은 것 — 이 셋이 체인 대조를
    # 통과해야 스윕 결과를 "lane 효과" 라고 읽을 수 있다
    PipelineSpec(retriever="hybrid", filter_mode="soft", reranker="rr", decompose=True,
                 lane_filter="soft"),
    PipelineSpec(retriever="hybrid", filter_mode="soft", reranker="rr", decompose=True,
                 lane_filter="exclude"),
]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label())
def test_wiring_matches_declared_order(spec: PipelineSpec) -> None:
    """조립이 `stage_order()` 와 같은 순서여야 한다."""
    assert_wiring_matches_spec(spec, _wrap(spec))


def test_dedup_comes_before_decompose() -> None:
    """🔴 **dedup 은 분해 앞이다.** 뒤에 두면 축 값별 통을 채운 뒤 지워 다양성을 깎는다(D-034)."""
    spec = PipelineSpec(retriever="dense", dedup="exact", decompose=True)
    order = spec.stage_order()
    assert order.index("post:dedup_exact") < order.index("post:decompose")
    chain = chain_of(_wrap(spec))
    assert chain.index("post:dedup_exact") < chain.index("post:decompose")


def test_mismatch_is_detected() -> None:
    """**어긋나면 반드시 터져야 한다** — 검사가 아무것도 안 걸러도 통과하면 의미가 없다."""
    spec = PipelineSpec(retriever="dense", dedup="exact")
    with pytest.raises(ValueError, match="선언과 조립이 어긋났다"):
        assert_wiring_matches_spec(spec, _Leaf("dense_exact"))   # dedup 을 빠뜨린 조립


# ── lane 필터 — 자리가 mode 로 갈린다 (D-033) ──────────────────────────
# 🔴 **이 테스트가 없으면 `exclude` 를 리랭커 뒤에 둬도 아무도 안 잡는다.**
# 그러면 "figure 를 뺐는데 표가 안 올라온다" 는 **측정 자체가 무효인** 결과가 나오고,
# 그걸 "가설 기각" 으로 읽는다. 2026-09-15 에 분해로 같은 사고를 한 번 겪었다

def test_lane_exclude_is_before_reranker():
    """`exclude` 는 후보를 없애므로 리랭커 **앞**이다."""
    sp = PipelineSpec(retriever="hybrid", reranker="bge_reranker_v2_m3",
                      lane_filter="exclude")
    order = sp.stage_order()
    assert order.index("retrieve:lane_exclude") < \
        next(i for i, s in enumerate(order) if s.startswith("rerank:"))
    sp.assert_order_valid()


def test_lane_soft_is_after_reranker():
    """`soft` 는 순위만 바꾸므로 리랭커 **뒤**다."""
    sp = PipelineSpec(retriever="hybrid", reranker="bge_reranker_v2_m3",
                      lane_filter="soft")
    order = sp.stage_order()
    assert order.index("post:lane_soft") > \
        next(i for i, s in enumerate(order) if s.startswith("rerank:"))
    sp.assert_order_valid()


def test_lane_off_adds_no_stage():
    """껐으면 단계가 **없어야 한다** — 있으면 체인 대조가 어긋난다."""
    order = PipelineSpec(retriever="hybrid", reranker="bge_reranker_v2_m3").stage_order()
    assert not any("lane" in s for s in order)


def test_lane_filter_in_label():
    """🔴 `label()` 에 실려야 한다 — 빠지면 `regress` 가 두 구성을 **같다고** 본다 (D-052)."""
    base = PipelineSpec(retriever="hybrid", reranker="bge_reranker_v2_m3", decompose=True,
                        filter_mode="soft")
    assert base.label() != base.model_copy(update={"lane_filter": "exclude"}).label()
    # ▲ 라벨 **끝**이 아니다 — `dc`·`dd` 가 뒤에 붙는다. 토큰 포함으로 본다
    assert "lne" in base.model_copy(update={"lane_filter": "exclude"}).label().split("+")
    assert "lns" in base.model_copy(update={"lane_filter": "soft"}).label().split("+")
    assert "lne" not in base.label().split("+")


def test_lane_retriever_rejects_off():
    """`off` 로 감싸는 것을 **거부한다** — 조용히 통과시키면 선언과 조립이 어긋난다."""
    from rag.retrievers import LaneFilteredRetriever
    with pytest.raises(ValueError):
        LaneFilteredRetriever(object(), {}, mode="off")
    with pytest.raises(ValueError):
        LaneFilteredRetriever(object(), {}, mode="exclude", lanes=())
