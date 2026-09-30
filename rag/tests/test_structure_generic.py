"""구조 어댑터 — **포맷을 모르는 경로가 있어야 한다.**

🔴 **왜 생겼나 `[실측 2026-09-17]`** — `StructureSourceBase.build()` 가 **원본 파일 경로만**
받아서 어댑터가 파일을 다시 열어야 했다. 그래서 markdown 파서가 heading 을
`ParsedArtifact.outline` 으로 줬는데도 **받을 자리가 없어 버려졌다.**
*"구조 어댑터가 PDF 전용"* 의 원인은 포맷이 아니라 **입력 계약**이었다.
"""
from __future__ import annotations

import pytest

from rag.schema.document import OutlineEntry, ParsedArtifact, ParserStatus, RawPage
from rag.structure import NodeType, StructureResolver
from rag.structure.parsed_outline import ParsedOutlineSource


def _art(levels: list[tuple[int, str]]) -> ParsedArtifact:
    return ParsedArtifact(
        parsed_id="d::p::v1", document_id="d", parser_id="p", parser_version="1",
        status=ParserStatus.OK, raw_pages=[RawPage(page_no=1, text="x")],
        outline=[OutlineEntry(level=lv, title=t, page_no=1) for lv, t in levels])


def test_outline_becomes_a_tree():
    st = ParsedOutlineSource().build("x.md", "d", artifact=_art(
        [(1, "문서"), (2, "1. 개요"), (2, "2. 사양"), (3, "2-1. 표")]))
    by_id = {n.node_id: n for n in st.nodes}
    root = next(n for n in st.nodes if n.node_type is NodeType.ROOT)
    top = [n for n in st.nodes if n.parent_id == root.node_id]
    assert len(top) == 1 and top[0].title == "문서"
    sub = [n for n in st.nodes if n.parent_id == top[0].node_id]
    assert [n.title for n in sub] == ["1. 개요", "2. 사양"]
    deep = [n for n in st.nodes if by_id.get(n.parent_id or "") in sub]
    assert [n.title for n in deep] == ["2-1. 표"]


def test_skipped_levels_do_not_break_the_tree():
    """`#` 다음 `###` — **없는 부모를 만들지 않는다.** 가장 가까운 상위에 붙인다."""
    st = ParsedOutlineSource().build("x.md", "d", artifact=_art([(1, "A"), (3, "B")]))
    a = next(n for n in st.nodes if n.title == "A")
    b = next(n for n in st.nodes if n.title == "B")
    assert b.parent_id == a.node_id and b.level == 3


def test_missing_artifact_fails_loudly():
    # 조용히 ROOT 만 내면 "구조가 없다" 와 "잘못 불렀다" 가 같아진다
    with pytest.raises(ValueError, match="artifact"):
        ParsedOutlineSource().build("x.md", "d")


def test_markdown_heading_has_no_markup():
    """🔴 `#` 는 마크업이지 본문이 아니다.

    전에는 `outline` 에는 제목만, `blocks` 에는 `## 1. 개요` 를 담아 **같은 파서 안에서
    불일치**였고, 그래서 구조 매칭이 20% 밖에 안 붙었다.
    """
    from pathlib import Path
    from rag.parsers.markdown import MarkdownParser
    from rag.schema.document import RawDocument
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.md"
        p.write_text("# 제목\n\n본문이다.\n\n## 1. 개요\n\n내용.\n", encoding="utf-8")
        doc = RawDocument(document_id="d", source_path=str(p), source_filename_raw="x.md",
                          content_hash="sha256:0", mime_type="text/markdown")
        art = MarkdownParser().parse(doc, p)

    heads = [b.text for b in art.units()[0].blocks if b.block_type == "heading"]   # MD 는 문서 그릇 하나 (P-064 · 3c)
    assert heads == ["제목", "1. 개요"], f"마크업이 남았다: {heads}"
    assert [e.title for e in art.outline] == heads, "outline 과 block 이 어긋난다"


def test_elements_without_index_are_still_candidates():
    """정수 순번이 없는 포맷(HTML·대화)도 제목으로 붙어야 한다.

    전에는 `by_page[e.page_no]` 로만 후보를 모아서 `page_no=None` 이면 **전부 놓쳤다.**
    """
    from rag.schema.element import (ElementType, Lane, NormalizedElement, Provenance,
                                    ProvenanceSource, SourceRole)
    els = [NormalizedElement(
        element_id=f"d::n{i}", document_id="d", unit="node", page_no=None,
        ref=f"css:h{i}", order_in_page=i, element_type=ElementType.HEADING, text=t,
        provenance=Provenance(lane=Lane.PROSE, sources=[
            ProvenanceSource(parsed_id="p", parser_id="x", role=SourceRole.TEXT)]))
        for i, t in enumerate(["첫 장 제목", "둘째 장 제목"])]

    st = ParsedOutlineSource().build("x.html", "d",
                                     artifact=_art([(1, "첫 장 제목"), (1, "둘째 장 제목")]))
    _st, rep = StructureResolver().resolve(st, els)
    assert rep.matched == 2, f"순번 없는 element 를 놓쳤다 ({rep.unmatched_titles})"
