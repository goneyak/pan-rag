"""P-064 ⑦ · 3d — 위치 표시는 렌더러 한 곳이다. **가짜 쪽이 사용자 화면에 안 나온다.**"""
from __future__ import annotations

from rag.context.citation import UNKNOWN, format_location, render_locator, render_span
from rag.normalize.build import locator_coverage
from rag.schema.chunk import Span
from rag.schema.locator import Locator


def test_pdf_page_is_unchanged():
    # 🔴 PDF 는 3d 전과 바이트 동일 — 시작 쪽만, 범위 표시 없음
    assert render_span(Span(unit="page", page_start=7, page_end=8)) == "p.7"


def test_html_never_shows_a_page():
    s = render_span(Span(unit="dom", external_ref="html>body>main>p[4]"))
    assert s == "dom html>body>main>p[4]"
    assert "p." not in s.split(" ")[0]


def test_unknown_is_unknown_not_page_question_mark():
    # 위치 없는 청크 · 본문 못 찾은 근거 — `p.?` 는 "쪽" 이라고 주장하므로 쓰지 않는다
    assert render_span(None) == UNKNOWN
    assert render_span(Span(unit="page")) == UNKNOWN
    assert render_locator(None) == UNKNOWN


def test_units_are_named():
    assert format_location("slide", 4) == "slide 4"
    assert format_location("sheet", 3, ref="Sales") == "sheet Sales"
    assert format_location("block", None, ref="block:7") == "block block:7"
    assert format_location("turn", 184) == "turn 184"


def test_long_refs_are_shortened_for_display_only():
    ref = "html>" + "div>" * 30 + "p[1]"
    out = render_locator(Locator(unit="dom", ref=ref))
    assert out.endswith("…") and len(out) < len(ref)


def test_joined_refs_show_first_and_mark_more():
    # span_of 는 여러 ref 를 `|` 로 잇는다 — 첫 것만 보이고 더 있다고 표시
    assert render_span(Span(unit="block", external_ref="block:1|block:2")) == "block block:1 외"


def test_page_unit_with_only_ref_does_not_invent_a_number():
    assert render_span(Span(unit="page", external_ref="f1")) == "f1"


def test_locator_coverage_counts_three_states():
    from rag.tests.test_locator import _el
    els = [_el("D::e0", "page", page=1), _el("D::e1", "dom", ref="#x"), _el("D::e2", "element")]
    assert locator_coverage(els) == {"exact": 1, "partial": 1, "none": 1}
