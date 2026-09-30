"""P-066 · P0-7a — 필터는 축 값을 `axis_value` 로 꺼낸다. **`facets` 가 도메인 축의 정본이다.**

전엔 `FilteredRetriever._field` 가 `getattr` 만 써서 `facets` 에만 있는 축(`model` 등)이 전부 `None` →
hard 필터에서 **통째로 탈락**했다. 1급 필드 축(`lane` 등)과 `edition` 별명은 전과 같게 동작해야 한다.
"""
from __future__ import annotations

from rag.query.base import FilterPlan, ResolvedFilter
from rag.retrievers.filtered import FilteredRetriever
from rag.schema.document import FacetedModel
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class _Chunk(FacetedModel):
    """축 값만 가진 최소 청크 — `edition` 별명 동기화는 `FacetedModel` 실물이 한다."""
    chunk_id: str
    lane: str | None = None
    edition: str | None = None


class _Base:
    """후보를 순서대로 돌려주는 가짜 검색기."""
    retriever_id = "fake"
    representation = "dense"

    def __init__(self, ids):
        self.ids = ids

    def search(self, query_vector, top_k, config):
        return RetrievalResult(query_id="q", experiment_id="x", query_text=config["query_text"],
                               retriever_id=self.retriever_id,
                               hits=[RetrievalHit(rank=i, chunk_id=c, score=1.0 / i)
                                     for i, c in enumerate(self.ids, start=1)])


class _Resolver:
    def __init__(self, field, values):
        self.plan = FilterPlan(query="q", filters=[ResolvedFilter(
            axis=field, field=field, mode="hard", values=values, resolved_by=["test"], rejected=[])])

    def resolve(self, qt):
        return self.plan


def _kept(chunks, field, values):
    by_id = {c.chunk_id: c for c in chunks}
    r = FilteredRetriever(_Base(list(by_id)), _Resolver(field, values), by_id, mode="hard")
    return [h.chunk_id for h in r.search(None, 10, {"query_text": "q"}).hits]


def test_first_class_field_axis_still_works():
    cs = [_Chunk(chunk_id="a", lane="table"), _Chunk(chunk_id="b", lane="prose")]
    assert _kept(cs, "lane", ["table"]) == ["a"]


def test_facet_only_axis_passes_hard_filter():
    # 🔴 전엔 여기서 [] 가 나왔다 — `getattr(chunk, "model")` 은 None 이다
    cs = [_Chunk(chunk_id="a", facets={"model": "m1"}), _Chunk(chunk_id="b", facets={"model": "m2"})]
    assert _kept(cs, "model", ["m1"]) == ["a"]


def test_missing_axis_is_rejected():
    # 값이 없는 청크는 **불일치** — None 을 통과시키면 메타데이터 미설정 청크가 필터를 뚫는다
    cs = [_Chunk(chunk_id="a", facets={"model": "m1"}), _Chunk(chunk_id="b")]
    assert _kept(cs, "model", ["m1"]) == ["a"]


def test_edition_alias_works_from_either_side():
    # 옛 1급 필드로 들어오든 facets 로 들어오든 같은 축이다 (양방향 동기화)
    cs = [_Chunk(chunk_id="a", edition="2026-08"), _Chunk(chunk_id="b", facets={"edition": "2026-08"}),
          _Chunk(chunk_id="c", edition="2025-11")]
    assert _kept(cs, "edition", ["2026-08"]) == ["a", "b"]


# ── F04 · 축별 배분도 같은 접근자를 쓴다 (2026-09-29) ─────────────────────────────
# 전엔 `DecomposedRetriever` 가 `getattr` 만 써서 facets 축의 통이 전부 비고,
# m1·m2 를 하나씩 줘야 할 자리에 **조용히** m1 두 개를 돌려줬다 — 외부 리뷰 재현.

def test_decomposed_allocates_facet_only_axis():
    from rag.retrievers.decomposed import DecomposedRetriever
    cs = [_Chunk(chunk_id="a", facets={"model": "m1"}), _Chunk(chunk_id="b", facets={"model": "m1"}),
          _Chunk(chunk_id="c", facets={"model": "m2"})]
    by_id = {c.chunk_id: c for c in cs}
    r = DecomposedRetriever(_Base(list(by_id)), _Resolver("model", ["m1", "m2"]), by_id, per_value_k=1)
    res = r.search(None, 2, {"query_text": "q"})
    assert [h.chunk_id for h in res.hits] == ["a", "c"]        # 전엔 ["a", "b"]
    assert all(h.score_breakdown["in_bucket"] == 1.0 for h in res.hits)
