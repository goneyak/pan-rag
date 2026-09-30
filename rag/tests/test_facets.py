"""축(facet) — **축은 하나가 아니고 이름도 `edition` 이 아니다.**

🔴 **왜 생겼나 `[실측 2026-09-17]`** — 앞 코퍼스는 축이 시점(판본) 하나였고 그래서
`edition` 이 1급 필드로 박혔다: 스키마 6곳, 코드 전체 **47건 / 29파일.**
장난감 코퍼스에서 축을 `model`(제품) 로 잡았더니 **`edition` 에 담겼다** —
담기긴 해서 **조용히 지나갔고**, 그래서 이 결합이 안 보였다.

여기가 지키는 것 셋:
① 축 이름이 `edition` 이 아니어도 **끝까지 흐른다**
② 축이 **둘 이상**일 수 있다
③ `edition` 과 `facets["edition"]` 은 **양방향으로 같다** — 기존 47곳이 안 깨진다
"""
from __future__ import annotations

import pytest

from rag.schema.document import RawDocument


def _doc(**kw) -> RawDocument:
    return RawDocument(document_id="d", source_path="x", source_filename_raw="x",
                       content_hash="sha256:0", mime_type="text/markdown", **kw)


def test_edition_fills_facets():
    # 기존 코드가 `edition=` 으로 넣는다 — 그게 facets 에도 있어야 한다
    d = _doc(edition="2026-08", edition_source="filename")
    assert d.facets["edition"] == "2026-08"


def test_facets_fills_edition():
    # 반대 방향 — 새 코드가 facets 로 넣어도 기존 47곳의 `.edition` 이 산다
    d = _doc(facets={"edition": "2025-11"}, edition_source="filename")
    assert d.edition == "2025-11"


def test_non_edition_axis_does_not_pretend_to_be_edition():
    """🔴 축이 시점이 아니면 `edition` 은 **비어 있어야 한다.** 채우면 이름이 거짓이 된다."""
    d = _doc(facets={"model": "m2"})
    assert d.facets == {"model": "m2"}
    assert d.edition is None


def test_multiple_axes():
    d = _doc(facets={"product": "A", "country": "KR", "revision": "3"})
    assert len(d.facets) == 3 and d.edition is None


@pytest.mark.parametrize("axis", ["model", "country", "revision", "edition"])
def test_axis_flows_to_chunk(axis):
    """층을 타고 내려가는지 — **여기서 끊기면 검색 필터가 축을 못 본다.**"""
    from rag import registry
    from rag.normalize import build_elements
    from rag.schema.document import ParsedArtifact, ParsedBlock, ParserStatus, RawPage
    from rag.structure.base import (DocumentStructure, NodeType, StructureNode,
                                    StructureOrigin)
    registry.load_builtins()

    doc = _doc(facets={axis: "v1"}, **({"edition_source": "manual"} if axis == "edition" else {}))
    art = ParsedArtifact(parsed_id="d::p::v1", document_id="d", parser_id="p",
                         parser_version="1", status=ParserStatus.OK,
                         raw_pages=[RawPage(page_no=1, blocks=[
                             ParsedBlock(block_type="text", text="본문")])])
    els = build_elements(art, doc, unit="page")
    assert els[0].facets == {axis: "v1"}, "층 3 에서 축이 끊겼다"

    root = StructureNode(node_id="r", document_id="d", node_type=NodeType.ROOT, title="t",
                         level=0, order=0, source=StructureOrigin.NONE,
                         element_ids=[e.element_id for e in els])
    chunks = registry.get("chunker", "block")().chunk(
        els, DocumentStructure(document_id="d", nodes=[root]), root, {"attach_context": False})
    assert chunks[0].facets == {axis: "v1"}, "층 4 에서 축이 끊겼다"
