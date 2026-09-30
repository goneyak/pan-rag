"""P-064 ④ · P0-3 3f — `Region`: surface(locator) 와 좌표 frame(coordinate_space) 을 가른다.

실측 근거(2026-09-28): 좌표 producer 는 Databricks ai_parse 하나인데 **입력에 따라 frame 이 다르다** —
JPG 입력은 원본 픽셀 1:1, PDF 입력은 벤더가 렌더한 frame(배율 미확인). 원점 좌상단 · y 아래로 증가.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag.normalize.build import IMAGE_NATIVE, PDF_RENDER, coordinate_space_of
from rag.schema.document import ParsedArtifact, ParserStatus, RawPage
from rag.schema.element import Region
from rag.schema.locator import Locator


def _r(page=1, cs="f", top=0.0, bottom=10.0) -> Region:
    return Region(locator=Locator(unit="page", index=page), coordinate_space=cs,
                  x0=0.0, x1=10.0, top=top, bottom=bottom)


def test_same_surface_same_known_frame_is_comparable():
    assert _r().comparable_with(_r())


def test_unknown_frames_are_not_comparable():
    # 🔴 None == None 은 같은 좌표계라는 증거가 아니다
    assert not _r(cs=None).comparable_with(_r(cs=None))
    assert not _r(cs="f").comparable_with(_r(cs=None))


def test_different_frames_or_surfaces_are_not_comparable():
    assert not _r(cs=IMAGE_NATIVE).comparable_with(_r(cs=PDF_RENDER))
    assert not _r(page=1).comparable_with(_r(page=2))


def test_region_needs_a_surface_and_ordered_coords():
    with pytest.raises(ValidationError):
        Region(coordinate_space="f", x0=0, x1=1, top=0, bottom=1)          # surface 없음
    with pytest.raises(ValidationError):
        _r(top=10.0, bottom=0.0)                                          # y 가 뒤집힘


def _art(cfg: dict, parser_id: str = "databricks/ai_parse_document") -> ParsedArtifact:
    return ParsedArtifact(parsed_id="p", document_id="d", parser_id=parser_id, parser_version="1",
                          parser_config=cfg, status=ParserStatus.OK, raw_pages=[RawPage(page_no=1, text="t")])


@pytest.mark.parametrize("cfg,want", [
    # 기록된 계보에서 **복원**한다 — ai_parse 에 실제로 넣은 파일의 확장자 (판정은 어댑터 `dbx_json` 몫)
    ({"source": "a.ai_parse.json", "volume": "/V/x/slide_06.jpg"}, IMAGE_NATIVE),      # 이미지 입력
    ({"source": "a.ai_parse.json", "volume": "/V/x/report.pdf"}, PDF_RENDER),            # PDF 입력
    ({"source": "a.ai_parse.json", "volume": "/V/x/a.PNG"}, IMAGE_NATIVE),
    ({"coordinate_space": "vendor.x"}, "vendor.x"),                                     # 파서 선언이 우선
    ({"source": "a.ai_parse.json"}, None),                                              # 입력 모름
    ({"source": "other.json", "volume": "/V/x/a.jpg"}, None),                           # 계보 모름
    ({}, None),
])
def test_coordinate_space_is_restored_not_guessed(cfg, want):
    assert coordinate_space_of(_art(cfg)) == want


def test_generic_core_does_not_sniff_file_suffixes():
    """포맷 결합 정리 (2026-09-29) — `.pdf`·`.jpg` 판정은 Databricks 어댑터에만 있다.
    계보가 databricks 가 아니면 같은 config 라도 generic 층은 **모른다**(None)."""
    cfg = {"source": "a.ai_parse.json", "volume": "/V/x/report.pdf"}
    assert coordinate_space_of(_art(cfg, parser_id="x")) is None
    # 사람 검증판은 `base_parser_id` 로 계보를 든다 — R4 r2 레인이 이 경로다
    assert coordinate_space_of(_art({**cfg, "base_parser_id": "databricks/ai_parse_document"},
                                    parser_id="human-verified/opus-read")) == PDF_RENDER


def test_enrich_does_not_measure_across_unknown_frames():
    # 좌표계를 모르면 간격·겹침 숫자는 뜻이 없다 — 캡션을 붙이지 않는다
    from rag.chunkers.enrich import find_context
    from rag.tests.test_chunkers import el
    from rag.schema.element import ElementType
    fig = el("e1", "1.9", etype=ElementType.FIGURE, bbox=_r(cs=None, top=100, bottom=300))
    cap = el("e2", "<캡션>", etype=ElementType.CAPTION, bbox=_r(cs=None, top=310, bottom=330))
    assert find_context(fig, [fig, cap]) == []
    fig_k = el("e1", "1.9", etype=ElementType.FIGURE, bbox=_r(cs="f", top=100, bottom=300))
    cap_k = el("e2", "<캡션>", etype=ElementType.CAPTION, bbox=_r(cs="f", top=310, bottom=330))
    assert find_context(fig_k, [fig_k, cap_k]) == [cap_k]


# ── P0-5 — 좌표 없는 element 의 읽기 순서 근접 ──────────────────────────────────────────────
def test_order_fallback_uses_same_page_and_adjacency():
    from rag.chunkers.enrich import find_context_by_order, resolve_context
    from rag.schema.element import (ElementType, Lane, NormalizedElement, Provenance,
                                    ProvenanceSource, SourceRole)

    def el(eid, etype, *, page, order, text="t"):
        return NormalizedElement(
            element_id=f"d::{eid}", document_id="d", element_type=etype, text=text,
            page_no=page, order_in_page=order,
            provenance=Provenance(sources=[ProvenanceSource(parsed_id="p", parser_id="x", role=SourceRole.TEXT)],
                                  lane=Lane.PROSE, selection_rule="t"))

    fig = el("f", ElementType.FIGURE, page=None, order=5)
    before = el("c1", ElementType.CAPTION, page=None, order=4)
    after = el("c2", ElementType.CAPTION, page=None, order=6)
    far = el("c3", ElementType.CAPTION, page=None, order=8)
    other_page = el("c4", ElementType.CAPTION, page=2, order=6)     # 문서 그릇(None) 과 다른 표면
    para = el("p", ElementType.PARAGRAPH, page=None, order=6)       # 붙일 수 있는 유형이 아니다

    got = find_context_by_order(fig, [fig, after, far, other_page, para, before])
    assert [e.element_id for e in got] == ["d::c1", "d::c2"]        # 읽기 순서로 정렬 · 앞뒤 하나씩

    ctx, scope = resolve_context(fig, [before, after])
    assert scope == "order" and len(ctx) == 2

    # 쪽이 있으면 같은 쪽만 본다
    fig_p2 = el("f2", ElementType.FIGURE, page=2, order=5)
    assert [e.element_id for e in find_context_by_order(fig_p2, [other_page, before])] == ["d::c4"]

