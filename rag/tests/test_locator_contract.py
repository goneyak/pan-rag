"""P-064 · P0-3 3b — `Locator` · `Span`(=LocatorRange) · `SourceLocator.unit` · `ContextChunk.span` 계약.

`test_locator.py` 는 **구조** `Locator`(닫힌 enum) 를 잰다. 이 파일은 통합 위치 계약이다 —
구조 쪽은 3d 에서 이쪽으로 흡수된다(`knowledge/locator-contract.md` §6).
"""
from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from rag.generators.base import ContextChunk
from rag.paths import PROJECT_ROOT as ROOT
from rag.schema.case import SourceLocator
from rag.schema.chunk import Span
from rag.schema.locator import Locator


# ── Locator ──────────────────────────────────────────────────────────────────
def test_locator_keeps_index_and_ref_together():
    # 🔴 index 와 ref 는 독립 — ref 가 있다고 쪽을 버리지 않는다 (옛 build.py docstring 폐기)
    loc = Locator(unit="page", index=3, ref="f1")
    assert (loc.unit, loc.index, loc.ref) == ("page", 3, "f1")


def test_locator_without_integer_order():
    # DOM·section 은 정수 순번이 없다 — 숫자를 지어내지 않는다
    loc = Locator(unit="dom", index=None, ref="#x")
    assert loc.index is None and loc.ref == "#x"


def test_locator_is_open_vocabulary():
    # enum 으로 닫지 않는다 — 새 포맷마다 코어를 고치지 않기 위해서다
    assert Locator(unit="turn", ref="turn:184").unit == "turn"


@pytest.mark.parametrize("kw", [
    dict(unit="page"),                    # 어디인지 없음 → Locator 가 아니라 None 이어야 한다
    dict(unit="dom", ref="   "),          # 공백 ref 는 ref 가 아니다
    dict(index=3),                        # 🔴 단위 기본값 없음 — 새 코드는 단위를 밝힌다
    dict(unit="", index=3),
    dict(unit="  ", index=3),
    dict(unit="page", index=0),           # 1-based
])
def test_locator_rejects_non_locations(kw):
    with pytest.raises(ValidationError):
        Locator(**kw)


def test_unknown_location_is_none_not_a_locator():
    # 위치를 모르면 None 이 자리를 차지한다 — ContextChunk.span 이 그 예
    c = ContextChunk(rank=1, chunk_id="d::e1", content="x", span=None)
    assert c.span is None


# ── Span = LocatorRange ──────────────────────────────────────────────────────
def test_span_from_locators_matches_legacy_json():
    # 🔴 **JSON 모양이 안 바뀐다** — 청크 artifact 가 바뀌면 frozen R4 대조가 흔들린다
    new = Span.from_locators(Locator(unit="page", index=7), Locator(unit="page", index=8))
    old = Span(unit="page", page_start=7, page_end=8)
    assert new.model_dump_json() == old.model_dump_json()


def test_span_single_unit_range():
    s = Span.from_locators(Locator(unit="slide", index=4))
    assert (s.page_start, s.page_end, s.unit) == (4, 4, "slide")


def test_span_rejects_cross_unit_range():
    # page 3 → dom #foo 는 범위가 아니다
    with pytest.raises(ValueError, match="unit"):
        Span.from_locators(Locator(unit="page", index=3), Locator(unit="dom", ref="#foo"))


def test_span_rejects_diverging_refs():
    # 평평한 Span 은 ref 자리가 하나 — 한쪽을 조용히 버리지 않는다
    with pytest.raises(ValueError, match="ref"):
        Span.from_locators(Locator(unit="page", index=13, ref="f1"),
                           Locator(unit="page", index=14, ref="f3"))


def test_span_views_round_trip():
    s = Span(unit="page", page_start=7, page_end=8, external_ref="f1")
    assert s.start == Locator(unit="page", index=7, ref="f1")
    assert s.end == Locator(unit="page", index=8, ref="f1")
    assert Span.from_locators(s.start, s.end) == s


def test_span_ref_only_views():
    # 정수 순번 없는 범위 — 끝점도 ref 만 갖는다
    s = Span(unit="turn", external_ref="turn:184-191")
    assert s.start == s.end == Locator(unit="turn", ref="turn:184-191")


# ── SourceLocator (골든) ─────────────────────────────────────────────────────
def test_legacy_golden_json_reads_as_page():
    # 옛 골든 JSON 에는 unit 키가 없다 — 쪽 기반으로 만들어졌으므로 page 로 읽는다
    loc = SourceLocator.model_validate({"page_start": 3, "page_end": 3, "external_ref": None})
    assert loc.unit == "page"


def test_explicit_unit_is_kept():
    assert SourceLocator(unit="slide", page_start=4).unit == "slide"


@pytest.mark.parametrize("unit", [None, ""])
def test_blank_unit_is_not_legacy(unit):
    # 키가 **있는데** 비었다 = 누가 단위를 비운 것 — 옛 파일로 봐주지 않는다
    with pytest.raises(ValidationError):
        SourceLocator.model_validate({"unit": unit, "page_start": 3})


def test_golden_locator_still_requires_a_location():
    # P-064 의 "위치 없음 허용" 은 파서 element 얘기다. 사람이 쓴 정답 근거는 위치가 필수
    with pytest.raises(ValidationError):
        SourceLocator(unit="page")


def test_new_code_names_the_unit():
    """🔴 새 코드는 `SourceLocator(...)` 에 unit 을 **밝힌다** — 레거시 기본값에 기대지 않는다.

    `_legacy_unit` 은 생성자 호출과 JSON 읽기를 구분하지 못한다(둘 다 dict 로 들어온다).
    그래서 규칙을 스키마가 아니라 **소스 대조**로 집행한다. 테스트 파일은 옛 모양 호환을
    재는 곳이라 뺀다.
    """
    offenders = []
    for base in ("rag", "runners"):
        for p in (ROOT / base).rglob("*.py"):
            if "tests" in p.parts:
                continue
            src = p.read_text(encoding="utf-8")
            for m in re.finditer(r"(?<!class )SourceLocator\(([^)]*)\)", src):
                if "unit=" not in m.group(1):
                    line = src.count("\n", 0, m.start()) + 1
                    offenders.append(f"{p.relative_to(ROOT)}:{line}")
    assert not offenders, f"unit 없이 SourceLocator 를 만드는 곳: {offenders}"


# ── ContextChunk ─────────────────────────────────────────────────────────────
def test_context_chunk_carries_span():
    s = Span(unit="page", page_start=7, page_end=8)
    c = ContextChunk(rank=1, chunk_id="d::e1", content="x", span=s)
    assert c.span.start == Locator(unit="page", index=7)


def test_context_chunk_has_no_legacy_page_field():
    # 3d 에서 `page_start` 호환 칸을 지웠다 — unit 없는 정수는 "p.3" 인지 "slide 3" 인지 못 가른다
    with pytest.raises(ValidationError):
        ContextChunk(rank=1, chunk_id="d::e1", content="x", page_start=7)


# ── 구조 층 (3e) — 구조 전용 Locator 폐기 ────────────────────────────────────
def test_structure_uses_the_unified_locator():
    # 위치 정본이 둘이던 결합 — 구조 층이 같은 타입을 쓴다
    import rag.structure as st
    import rag.structure.base as sb
    assert st.Locator is Locator
    assert not hasattr(sb, "LocatorUnit") and not hasattr(st, "LocatorUnit")


def test_markdown_outline_keeps_its_location(tmp_path):
    # 🔴 전에는 닫힌 enum 이라 MD·HTML 목차가 위치를 **버렸다**(None). 이제 파서가 밝힌 블록 단위로 담는다
    from rag.parsers.markdown import MarkdownParser
    from rag.schema.document import RawDocument
    from rag.structure.parsed_outline import ParsedOutlineSource
    p = tmp_path / "x.md"
    p.write_text("# 제목\n\n본문.\n\n## 둘째\n\n내용.\n", encoding="utf-8")
    art = MarkdownParser().parse(RawDocument(document_id="d", source_path=str(p), source_filename_raw="x.md",
                                             content_hash="sha256:0", mime_type="text/markdown"), p)
    nodes = [n for n in ParsedOutlineSource(unit="page").build(p, "d", artifact=art).nodes if n.locator]
    # 코퍼스 unit 이 "page" 여도 ref 만 있는 목차에 "page" 를 붙이지 않는다 — 쪽이라고 거짓말하게 된다
    assert [(n.locator.unit, n.locator.index, n.locator.ref) for n in nodes] == \
        [("block", None, "block:0"), ("block", None, "block:2")]


def test_paged_outline_keeps_corpus_unit():
    from rag.schema.document import OutlineEntry
    from rag.structure.parsed_outline import ParsedOutlineSource
    src = ParsedOutlineSource(unit="slide")
    assert src._locator(OutlineEntry(level=1, title="t", page_no=4)) == Locator(unit="slide", index=4)


# ── 평가 조인 (3e) — `same_place` 한 곳 ────────────────────────────────────
def test_page_evidence_joins_legacy_and_new_rows_the_same():
    from rag.evaluation.parser_fidelity import same_place
    ev = {"doc": "D", "page": 11}                       # 골든 작성 도구의 옛 형식 — unit 없음
    assert same_place({"doc_id": "D", "page": 11}, ev)                     # 3e 전 export
    assert same_place({"doc_id": "D", "page": 11, "unit": "page"}, ev)     # 3e 후 export
    assert not same_place({"doc_id": "D", "page": 11, "unit": "slide"}, ev)  # 쪽 11 ≠ 슬라이드 11
    assert not same_place({"doc_id": "D", "page": 12}, ev)
    assert not same_place({"doc_id": "E", "page": 11}, ev)


def test_pageless_evidence_is_document_level():
    # 🔴 전에는 쪽 없는 조각(page=None)이 **어떤 근거와도 안 맞았다**. 위치 없는 근거는 문서 수준으로
    from rag.evaluation.parser_fidelity import same_place
    ev = {"doc": "D", "quote": "x"}
    assert same_place({"doc_id": "D", "page": None, "unit": "dom", "ref": "#a"}, ev)
    assert not same_place({"doc_id": "E", "page": None}, ev)


def test_structural_gate_counts_containers_not_pages():
    # 쪽 없는 문서는 그릇 하나로 센다 — 옛 PDF 행은 전과 같은 수
    from rag.evaluation.parsing_qa import StructuralCriterion, check_structural
    crit = StructuralCriterion(min_pages=1, min_elements=1, max_empty_ratio=1, max_duplicate_ratio=1)
    rows = [{"doc_id": "H", "page": None, "unit": "dom", "ref": f"#{i}", "text": f"t{i}"} for i in range(3)]
    rows += [{"doc_id": "P", "page": p, "text": f"p{p}"} for p in (1, 2)]
    assert check_structural(rows, crit).stats["pages"] == 3
