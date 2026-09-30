"""위치 계약 — **쪽(page)이 유일한 단위가 아니다.**

여기가 지키는 것 하나: *슬라이드·셀·DOM·대화를 담은 청크가 스키마를 통과하고,
위치가 없는 조각과 unit 이 섞인 청크는 통과하지 못한다.*
이게 깨지면 PDF 밖의 어떤 포맷도 붙일 수 없다.
"""
import pytest
from pydantic import ValidationError

from rag.chunkers.base import span_of
from rag.schema.element import (ElementType, Lane, NormalizedElement,
                                Provenance, ProvenanceSource, SourceRole)


def _el(eid: str, unit: str, page: int | None = None, ref: str | None = None) -> NormalizedElement:  # noqa: E501
    return NormalizedElement(
        element_id=eid, document_id="D1", unit=unit, page_no=page, ref=ref,
        order_in_page=0, element_type=ElementType.PARAGRAPH, text="본문",
        provenance=Provenance(lane=Lane.PROSE, sources=[
            ProvenanceSource(parsed_id="p1", parser_id="x", role=SourceRole.TEXT)]))


@pytest.mark.parametrize("unit,pages,ref,want", [
    ("page",  [7, 8], None,             (7, 8, None)),                    # 회귀 — PDF 가 그대로 산다
    ("slide", [2, 3], None,             (2, 3, None)),                    # PPTX
    ("sheet", [1],    None,             (1, 1, None)),                    # XLSX
    ("node",  [],     "css:#a",         (None, None, "css:#a")),          # HTML — 정수 순서가 없다
    ("turn",  [],     "turn:184-191",   (None, None, "turn:184-191")),    # 대화
])
def test_span_carries_every_unit(unit, pages, ref, want):
    els = [_el(f"D1::e{i}", unit, page=p) for i, p in enumerate(pages)] or [_el("D1::e0", unit, ref=ref)]
    s = span_of(els)
    assert (s.page_start, s.page_end, s.external_ref) == want
    assert s.unit == unit


def test_element_without_any_location_is_accepted():
    # 🔴 **계약이 뒤집혔다** (P-064 ⑥ · 3d). 전에는 거부했다 — 위치를 못 주는 입력의 **내용**을 버리면
    # 인용 정밀도 문제가 검색 정보 손실로 바뀐다. 출처 귀속(document_id·provenance)만 필수다
    e = _el("D1::e0", "page")
    assert e.locator is None


def test_unlocated_element_does_not_poison_a_chunk():
    # 위치 없는 element 는 범위에 아무 말도 안 한다 — unit 이 달라도 "섞였다" 로 죽지 않는다
    s = span_of([_el("D1::e0", "page", page=3), _el("D1::e1", "element")])
    assert (s.unit, s.page_start, s.page_end) == ("page", 3, 3)


def test_chunk_of_only_unlocated_elements_has_no_location():
    s = span_of([_el("D1::e0", "element")])
    assert s.start is None and s.end is None


def test_mixed_units_in_one_chunk_are_rejected():
    # 쪽 3 과 슬라이드 3 은 같은 3 이 아니다 — min/max 가 뜻을 잃는다
    with pytest.raises(ValueError, match="unit 이 섞였다"):
        span_of([_el("D1::e0", "page", page=1), _el("D1::e1", "slide", page=1)])


# ── 🔴 두 좌표축은 같이 산다 `[실측 2026-09-16]` ─────────────────────────────
# 전에는 배타였다: ref 가 있으면 정수 위치를 버리고(normalize), 정수 위치가 있으면
# ref 를 버렸다(span_of). 슬라이드 8 의 도형 17 은 **둘 다 있어야 위치가 성립한다.**

@pytest.mark.parametrize("unit,page,ref", [
    ("slide", 8, "shape:17"),        # PPTX — 몇 번째 슬라이드의 어느 도형
    ("sheet", 3, "B4:H19"),          # XLSX — 몇 번째 시트의 어느 범위
    ("page", 12, "figure:3"),        # PDF — 12쪽의 세 번째 그림
])
def test_index_and_ref_survive_together(unit, page, ref):
    e = _el("D1::e0", unit, page=page, ref=ref)
    assert (e.page_no, e.ref) == (page, ref), "element 에서 한 축이 사라졌다"

    s = span_of([e])
    assert s.unit == unit
    assert s.page_start == page and s.page_end == page, "span 에서 정수 위치가 사라졌다"
    assert s.external_ref == ref, "span 에서 ref 가 사라졌다"


def test_element_id_carries_both_axes():
    """id 는 유일성을 지켜야 한다 — 같은 쪽의 다른 도형이 충돌하면 안 된다."""
    from rag.normalize.build import build_elements
    from rag.schema.document import (ParsedArtifact, ParsedBlock, ParserStatus,
                                     RawDocument, RawPage)
    doc = RawDocument(document_id="D1", source_path="x.pptx", source_filename_raw="x.pptx",
                      content_hash="sha256:0", mime_type="application/octet-stream")
    art = ParsedArtifact(
        parsed_id="D1::p::v1", document_id="D1", parser_id="p", parser_version="1",
        status=ParserStatus.OK,
        raw_pages=[RawPage(page_no=8, blocks=[
            ParsedBlock(block_type="text", text="첫 도형", extra={"ref": "shape:17"}),
            ParsedBlock(block_type="text", text="둘째 도형", extra={"ref": "shape:18"}),
        ])])
    els = build_elements(art, doc, unit="slide")
    assert len({e.element_id for e in els}) == 2, "같은 슬라이드의 두 도형 id 가 충돌한다"
    assert [(e.page_no, e.ref) for e in els] == [(8, "shape:17"), (8, "shape:18")]
