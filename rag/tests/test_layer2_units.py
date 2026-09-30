"""P-064 · P0-3 3c — **층 2 에서 가짜 쪽이 사라졌다.**

3c 이후 하류에 옛 `p.1` 표시가 남아 있을 수는 있어도(인용은 3d), **가짜 위치의 생산원은 끊겨 있어야 한다.**
여기서 잰다: 파서가 내는 그릇(`RawUnit`)과 층 3 이 옮긴 element 의 위치.

▲ HTML 파서는 여기 없다 — 테스트 환경(`./run.sh test`)에 bs4 가 없다. `importorskip` 로 건너뛰면
회귀가 조용히 안 돈다(run.sh 규약). HTML 은 실물 코퍼스(`corpus.kari`)로 게이트에서 따로 잰다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.normalize.build import build_elements, element_id
from rag.parsers.dbx_json import DatabricksJsonParser
from rag.parsers.markdown import MarkdownParser
from rag.schema.document import (Locator, OutlineEntry, ParsedArtifact, ParserStatus,
                                 RawDocument, RawPage, RawUnit)


def _doc(p: Path, mime: str) -> RawDocument:
    return RawDocument(document_id="d", source_path=str(p), source_filename_raw=p.name,
                       content_hash="sha256:0", mime_type=mime)


# ── Markdown ─────────────────────────────────────────────────────────────────
@pytest.fixture
def md_art(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("# 제목\n\n본문이다.\n\n## 1. 개요\n\n| a | b |\n", encoding="utf-8")
    return MarkdownParser().parse(_doc(p, "text/markdown"), p)


def test_markdown_is_one_document_container(md_art):
    # 그릇 = 문서 하나. 위치는 "이 문서 전체" — 아는 위치이지 None(모름)이 아니다
    assert md_art.raw_pages == []
    [u] = md_art.raw_units
    assert u.locator == Locator(unit="document", ref="d")
    assert u.element_unit == "block"


def test_markdown_elements_carry_block_locations_not_fake_pages(md_art):
    els = build_elements(md_art, _doc(Path("x.md"), "text/markdown"))
    assert els
    for i, e in enumerate(els):
        assert e.page_no is None, f"{e.element_id}: 쪽 없는 문서에 쪽이 생겼다"
        # 🔴 그릇의 document locator 가 element 로 내려오면 안 된다 — 블록 위치가 뭉갠다
        assert e.unit == "block"
        assert e.ref == f"block:{[0, 1, 2, 3][i]}"
        assert "::p1::" not in e.element_id


def test_markdown_outline_points_at_blocks(md_art):
    assert [(o.page_no, o.ref) for o in md_art.outline] == [(None, "block:0"), (None, "block:2")]


# ── Databricks ───────────────────────────────────────────────────────────────
def _dbx(tmp_path, elements) -> ParsedArtifact:
    p = tmp_path / "x.ai_parse.json"
    p.write_text(json.dumps({"document": {"elements": elements, "pages": [{}]}}), encoding="utf-8")
    return DatabricksJsonParser().parse(_doc(p, "application/json"), p)


def test_dbx_without_bbox_is_unknown_not_page_one(tmp_path):
    # 🔴 bbox 가 없으면 쪽을 모른다 — 전에는 page_id 기본값 0 → **1쪽**으로 조용히 들어갔다
    art = _dbx(tmp_path, [
        {"id": 1, "type": "text", "content": "쪽 있음", "bbox": [{"page_id": 2, "coord": [0, 0, 1, 1]}]},
        {"id": 2, "type": "text", "content": "쪽 모름"},
    ])
    assert [p.page_no for p in art.raw_pages] == [3]            # 1쪽 그릇이 생기지 않았다
    [orphan] = art.raw_units
    assert orphan.locator is None
    els = build_elements(art, _doc(Path("x"), "application/json"))
    known, unknown = els
    assert (known.page_no, known.region.locator.index) == (3, 3)
    assert unknown.page_no is None and unknown.region is None
    # 🔴 `el:2` 는 벤더 출력 안 식별자라 **원문 위치가 아니다** (3d) — 위치 칸이 아니라 metadata 로
    assert unknown.ref is None and unknown.locator is None
    assert unknown.metadata["vendor_ref"] == "el:2"
    assert unknown.element_id == "d::e2"


def test_dbx_with_pages_only_keeps_old_ids(tmp_path):
    # 쪽 있는 벤더 출력은 3c 전과 같은 ID — econ 코퍼스가 이 경로다
    art = _dbx(tmp_path, [{"id": 7, "type": "text", "content": "x",
                           "bbox": [{"page_id": 0, "coord": [0, 0, 1, 1]}]}])
    assert art.raw_units == []
    [e] = build_elements(art, _doc(Path("x"), "application/json"))
    assert e.element_id == "d::p1::el:7::e1"


# ── ID 규칙 ──────────────────────────────────────────────────────────────────
def test_element_id_with_index_is_unchanged():
    assert element_id("d", 13, "page", None, 4) == "d::p13::e4"
    assert element_id("d", 8, "slide", "shape:17", 2) == "d::p8::shape:17::e2"


def test_element_id_without_index_digests_raw_ref():
    ref = "html>body>main>div[2]>h3[1]"
    assert element_id("d", None, "dom", ref, 3) == \
        f"d::dom:r{hashlib.sha256(ref.encode('utf-8')).hexdigest()}::e3"


@pytest.mark.parametrize("a,b", [("A", "a"), ("A", " A"), ("\u00e9", "e\u0301")])
def test_element_id_does_not_normalize_ref(a, b):
    # 🔴 ref 를 정규화하지 않는다 — 대소문자·공백·유니코드 조합형이 다르면 다른 identity
    assert element_id("d", None, "dom", a, 1) != element_id("d", None, "dom", b, 1)


def test_element_id_tail_is_always_serial():
    # chunk_id 는 꼬리만 쓴다 — 어떤 형식이든 마지막 조각은 e<n>
    for eid in (element_id("d", 1, "page", None, 5), element_id("d", None, "dom", "a::b", 5),
                element_id("d", None, "dom", None, 5)):
        assert eid.split("::")[-1] == "e5"


# ── 그릇 · 목차 계약 ─────────────────────────────────────────────────────────
def test_pages_come_first_then_units():
    # 순서가 계약이다 — 일련번호가 이 순서로 매겨진다. 쪽이 앞이면 PDF 번호가 안 바뀐다
    art = ParsedArtifact(parsed_id="p", document_id="d", parser_id="x", parser_version="1",
                         status=ParserStatus.OK,
                         raw_pages=[RawPage(page_no=2, text="a")],
                         raw_units=[RawUnit(locator=None, element_unit="element", text="b")])
    assert [(u.locator.index if u.locator else None) for u in art.units("page")] == [2, None]


def test_page_adapter_keeps_corpus_unit():
    u = RawUnit.from_page(RawPage(page_no=4, text="x"), "slide")
    assert (u.locator, u.element_unit) == (Locator(unit="slide", index=4), "slide")


def test_empty_container_is_failure():
    with pytest.raises(ValidationError):
        RawUnit(locator=None, element_unit="element")


def test_outline_needs_page_or_ref():
    assert OutlineEntry(level=1, title="t", page_no=4).ref is None
    assert OutlineEntry(level=1, title="t", ref="block:7").page_no is None
    with pytest.raises(ValidationError):
        OutlineEntry(level=1, title="t")


def test_coordinates_without_page_stop(tmp_path):
    # 쪽을 모르는데 좌표가 있으면 어느 평면인지 모른다 — 쪽을 지어내 붙이지 않고 선다
    from rag.schema.document import ParsedBlock
    art = ParsedArtifact(parsed_id="p", document_id="d", parser_id="x", parser_version="1",
                         status=ParserStatus.OK,
                         raw_units=[RawUnit(locator=None, element_unit="element", blocks=[
                             ParsedBlock(block_type="text", text="x", bbox=[0, 0, 1, 1],
                                         extra={"ref": "el:1"})])])
    with pytest.raises(ValueError, match="쪽 번호가 없다"):
        build_elements(art, _doc(Path("x"), "application/json"))
