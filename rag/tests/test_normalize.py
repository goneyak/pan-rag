"""층 3 — `ParsedArtifact` → `NormalizedElement`. **파서가 준 것을 잃지 않는가.**

여기가 지키는 것 둘:
① 🔴 **좌표는 손실 없이 이어진다** — 전에는 `build_elements()` 가 `bbox` 를 아예 안 읽어서
   파서가 준 좌표가 통째로 사라졌다. 첫 코퍼스는 `runners/_corpus.py` 가 자기 코드로
   `BBox` 를 만들고 있어서 **그 구멍이 가려져 있었다** `[실측 2026-09-16]`.
② 🔴 **모르는 원어는 조용히 문단이 되지 않는다** — 전에는 `TYPE_MAP.get(..., PARAGRAPH)`
   였다. 매핑 등록을 빠뜨린 새 유형이 전부 문단으로 변조돼 색인에 들어갔다.
"""
from __future__ import annotations

import pytest

from rag.normalize.build import UnsupportedBlockType, build_elements, to_region
from rag.schema.locator import Locator
from rag.schema.document import (ParsedArtifact, ParsedBlock, ParserStatus,
                                 RawDocument, RawPage)


def _doc() -> RawDocument:
    return RawDocument(document_id="D1", source_path="x.pdf", source_filename_raw="x.pdf",
                       content_hash="sha256:0", mime_type="application/pdf")


def _art(blocks: list[ParsedBlock], page_no: int = 1) -> ParsedArtifact:
    return ParsedArtifact(
        parsed_id="D1::dbx::v1", document_id="D1",
        parser_id="databricks/ai_parse_document", parser_version="1",
        status=ParserStatus.OK, raw_pages=[RawPage(page_no=page_no, blocks=blocks)])


# ── ① 좌표 ────────────────────────────────────────────────────────────────

def test_bbox_survives_normalization():
    """실제 ai_parse_document 출력 모양이다 — coord 는 [x0, top, x1, bottom]."""
    art = _art([ParsedBlock(block_type="title", text="제목",
                            bbox=[335.0, 546.0, 1367.0, 808.0])])
    (e,) = build_elements(art, _doc(), unit="page")
    assert e.region is not None, "🔴 파서가 준 좌표가 사라졌다"
    assert (e.region.x0, e.region.top, e.region.x1, e.region.bottom) == (335.0, 546.0, 1367.0, 808.0)
    assert e.region.locator.index == e.page_no, "좌표의 쪽과 element 의 쪽이 어긋난다"


def test_missing_bbox_stays_none():
    # 좌표를 **못 주는** 파서(pypdf·markdown)에서 온 element. None 인 것도 사실이다
    (e,) = build_elements(_art([ParsedBlock(block_type="text", text="본문")]), _doc())
    assert e.region is None


@pytest.mark.parametrize("coord", [None, [], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
def test_to_region_rejects_malformed(coord):
    # 좌표가 4개가 아니면 **추측해서 채우지 않는다.** 없는 것으로 둔다
    assert to_region(coord, Locator(unit="page", index=1), None) is None


def test_bbox_count_is_preserved_across_a_batch():
    """일부만 좌표를 가진 묶음 — **가진 것은 전부 살아야 한다.**"""
    blocks = [ParsedBlock(block_type="text", text=f"b{i}",
                          bbox=[0.0, float(i), 10.0, float(i) + 5] if i % 2 == 0 else None)
              for i in range(6)]
    els = build_elements(_art(blocks), _doc())
    assert sum(1 for e in els if e.region) == 3, "좌표 보유 개수가 변했다"


# ── ② 모르는 원어 ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw_type", ["chart_xyz", "formula", "code", "form_field"])
def test_unknown_block_type_fails_loudly(raw_type):
    # 조용히 PARAGRAPH 가 되면 색인에서 뭐가 변조됐는지 아무도 모른다
    with pytest.raises(UnsupportedBlockType, match=raw_type):
        build_elements(_art([ParsedBlock(block_type=raw_type, text="내용")]), _doc())


@pytest.mark.parametrize("raw_type", ["text", "section_header", "title", "table",
                                      "figure", "caption", "footnote",
                                      "page_header", "page_number", "list"])
def test_known_block_types_pass(raw_type):
    """ai_parse_document 가 실제로 내는 원어 전부 — 하나라도 빠지면 33쪽이 통째로 멈춘다."""
    kw = {"html": "<table><tr><td>1</td></tr></table>"} if raw_type == "table" else {"text": "내용"}
    els = build_elements(_art([ParsedBlock(block_type=raw_type, **kw)]), _doc())
    assert len(els) == 1


# ── ③ id 유일성 — **여러 쪽을 넘어야 드러난다** ────────────────────────────

def test_element_id_tail_is_unique_across_pages():
    """🔴 `block` 전략이 `element_id.split("::")[-1]` 로 chunk_id 를 만든다.

    꼬리가 쪽마다 0 부터 다시 시작하면 **282개 청크가 27개로 뭉갠다** `[실측 2026-09-16]`.
    한 쪽짜리 문서(markdown toy)에서는 절대 안 드러난다 — 그래서 여기서 여러 쪽을 만든다.
    """
    pages = [RawPage(page_no=n, blocks=[ParsedBlock(block_type="text", text=f"p{n}-{i}")
                                        for i in range(3)])
             for n in range(1, 6)]
    art = ParsedArtifact(parsed_id="D1::p::v1", document_id="D1", parser_id="p",
                         parser_version="1", status=ParserStatus.OK, raw_pages=pages)
    els = build_elements(art, _doc())
    assert len(els) == 15
    tails = [e.element_id.rsplit("::", 1)[-1] for e in els]
    assert len(set(tails)) == 15, f"꼬리가 겹친다: {[t for t in tails if tails.count(t) > 1][:5]}"
    # 쪽 안 순서는 따로 살아 있어야 한다 — 두 가지는 다른 질문이다
    assert [e.order_in_page for e in els[:6]] == [0, 1, 2, 0, 1, 2]


def test_chunk_ids_stay_unique_through_chunking():
    """층 3 계약이 층 4 에서 실제로 지켜지는지 — **조립 경계를 건너서** 본다."""
    from rag.chunkers import assign_document_order
    from rag.structure.base import (DocumentStructure, NodeType, StructureNode,
                                    StructureOrigin)
    from rag import registry
    registry.load_builtins()

    pages = [RawPage(page_no=n, blocks=[ParsedBlock(block_type="text", text=f"본문 {n}-{i}")
                                        for i in range(4)])
             for n in range(1, 8)]
    art = ParsedArtifact(parsed_id="D1::p::v1", document_id="D1", parser_id="p",
                         parser_version="1", status=ParserStatus.OK, raw_pages=pages)
    els = build_elements(art, _doc())
    root = StructureNode(node_id="D1::root", document_id="D1", node_type=NodeType.ROOT,
                         title="D1", level=0, order=0, source=StructureOrigin.NONE,
                         element_ids=[e.element_id for e in els])
    chunks = assign_document_order(registry.get("chunker", "block")().chunk(
        els, DocumentStructure(document_id="D1", nodes=[root]), root,
        {"max_chars": 3000, "attach_context": False}) or [])
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == 28
    assert len(set(ids)) == len(ids), f"chunk_id 충돌 {len(ids) - len(set(ids))}건 — 색인에서 덮어써진다"


# ── P0-4a L3 — element 입구는 artifact **목록**이고, 둘 이상이면 선다 ─────────────────────
def test_build_document_single_is_identical_to_build_elements():
    """채택 1개 경로 — `build_elements` 와 한 바이트도 다르지 않다 (R4 바이트 동일의 근거)."""
    from rag.normalize import build_document
    art = _art([ParsedBlock(block_type="text", text="a"), ParsedBlock(block_type="text", text="b")])
    one = [e.model_dump(mode="json") for e in build_elements(art, _doc())]
    two = [e.model_dump(mode="json") for e in build_document([art], _doc())]
    assert one == two


def test_build_document_refuses_two_artifacts_loudly():
    """🔴 두 파서 결과가 들어오면 **조용히 합치지 않는다** — 합칠 규칙(selection·fusion)은 P0-4b 가
    근거를 잰 뒤 정한다. 그 전까지는 서는 게 계약이다 (RUNBOOK §2: 두 벌은 따로 색인해 비교)."""
    from rag.normalize import FusionNotWired, build_document
    a = _art([ParsedBlock(block_type="text", text="a")])
    b = a.model_copy(update={"parsed_id": "D1::other::v1", "parser_id": "other"})
    with pytest.raises(FusionNotWired) as e:
        build_document([a, b], _doc())
    assert "P0-4b" in str(e.value) and "other" in str(e.value)


def test_build_document_refuses_empty():
    """빈 목록을 빈 element 로 바꾸지 않는다 — "내용이 없다" 로 둔갑한다."""
    from rag.normalize import build_document
    with pytest.raises(ValueError):
        build_document([], _doc())


@pytest.mark.xfail(strict=True, raises=NotImplementedError,
                   reason="P0-4b — 두 artifact 를 합칠 때 element_id 꼬리(serial)가 문서 안에서 이어져야 한다. "
                          "4b 가 fusion 을 구현하는 순간 이 xfail 이 XPASS 로 깨져 계약을 뒤집게 강제한다")
def test_fusion_keeps_serial_continuous_across_artifacts():
    from rag.normalize import build_document
    a = _art([ParsedBlock(block_type="text", text="a")])
    b = a.model_copy(update={"parsed_id": "D1::other::v1", "parser_id": "other"})
    els = build_document([a, b], _doc())
    tails = [e.element_id.split("::")[-1] for e in els]
    assert len(tails) == len(set(tails)) == 2
