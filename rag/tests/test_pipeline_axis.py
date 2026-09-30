"""파이프라인이 **축 이름을 박지 않는가.**

🔴 이 프로젝트의 남은 결합 4곳 중 하나가 여기였다 — `runner.py` 가
`f.axis == "edition"` 과 `chunk.edition` 을 직접 읽어서, 축이 `edition` 이 아닌 코퍼스에서는
**완성도 관문이 조용히 안 돌았다.** 그리고 그 사실이 *"질의가 단일 항목"* 으로 기록됐다.
"""

from __future__ import annotations

from rag.pipeline.runner import axis_value, completeness_inputs
from rag.query.base import FilterPlan, ResolvedFilter
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure, content_hash
from rag.schema.element import ElementType, Lane


def chunk(cid: str, *, facets: dict | None = None, edition: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=cid, document_id="D1", content="본문", content_raw="본문",
        element_type=ElementType.PARAGRAPH, lane=Lane.PROSE,
        chunker_id="flow", chunker_config={}, structure_node_id="D1::root",
        span=Span(unit="page", page_start=1, page_end=1),
        facets=facets or {}, edition=edition,
        token_measure=TokenMeasure(value=1, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79),
        char_count=2, content_raw_hash=content_hash("본문"),
        lineage=Lineage(raw_document_id="D1", parsed_ids=["p1"], element_ids=[cid]))


def plan_of(axis: str, field: str, values: list[str]) -> FilterPlan:
    return FilterPlan(query="q", filters=[ResolvedFilter(
        axis=axis, field=field, mode="hard", values=values,
        resolved_by=["test"], rejected=[])])


def test_axis_value_reads_facets_first():
    """🔴 `facets` 가 정본이고 1급 필드는 별명이다 (P-011).
    `getattr` 만 쓰면 `facets` 에만 있는 축을 **`None`** 으로 읽고,
    그러면 관문이 전부 "검색 탓" 으로 귀속한다 — **거짓 귀속**이다."""
    assert axis_value(chunk("c1", facets={"model": "M2"}), "model") == "M2"
    assert axis_value(chunk("c2", edition="2026-08"), "edition") == "2026-08"
    assert axis_value(chunk("c3"), "model") is None          # 없으면 없다고 한다


def test_non_edition_axis_actually_reaches_the_guard():
    """축이 `model` 인 코퍼스 — 전에는 `required` 가 **항상 비어** 관문이 건너뛰었다."""
    chunks = {"c1": chunk("c1", facets={"model": "M1"}),
              "c2": chunk("c2", facets={"model": "M2"})}
    axis, required, ctx = completeness_inputs(
        plan_of("model", "model", ["M1", "M2"]), ["c1", "c2"], chunks)
    assert axis == "model"
    assert required == ["M1", "M2"]                          # 🔴 더 이상 비지 않는다
    assert [v for _cid, _t, v in ctx] == ["M1", "M2"]        # 축 값이 실제로 붙는다


def test_edition_axis_still_works():
    """회귀 — 앞 코퍼스 경로가 그대로 살아 있어야 한다."""
    chunks = {"c1": chunk("c1", edition="2025-08"), "c2": chunk("c2", edition="2025-11")}
    axis, required, ctx = completeness_inputs(
        plan_of("edition", "edition", ["2025-08", "2025-11"]), ["c1", "c2"], chunks)
    assert axis == "edition"
    assert [v for _cid, _t, v in ctx] == ["2025-08", "2025-11"]


def test_two_axes_are_not_judged():
    """🔴 관문이 `not_checked` 에 *"축이 하나일 때만 본다"* 고 선언해 뒀다.
    하나를 골라서 재면 **그 수가 거짓**이 된다."""
    p = FilterPlan(query="q", filters=[
        ResolvedFilter(axis="model", field="model", mode="hard", values=["M1", "M2"],
                       resolved_by=["t"], rejected=[]),
        ResolvedFilter(axis="doc_type", field="doc_type", mode="hard", values=["manual"],
                       resolved_by=["t"], rejected=[])])
    axis, required, ctx = completeness_inputs(p, ["c1"], {})
    assert required == [] and ctx == []


def test_no_axis_in_query_is_reported_as_unknown():
    """축 단서가 없는 질의 — 정상이다. 관문이 `skip_reason` 으로 남긴다."""
    axis, required, ctx = completeness_inputs(FilterPlan(query="q"), ["c1"], {})
    assert (axis, required, ctx) == ("unknown", [], [])
