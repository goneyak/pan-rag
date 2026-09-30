"""전략별 청커 계약.

**형태가 아니라 "그 전략이 하기로 한 것"을 잰다** — `recursive` 는 상한을 지키나,
`whole` 은 상한을 넘어도 안 자르나, `record` 는 헤더를 행마다 붙이나.
"""

from __future__ import annotations

from datetime import date

import pytest

from rag.chunkers import (BlockChunker, RecordChunker, RecursiveChunker,
                          WholeChunker)
from rag.chunkers.base import estimate_tokens
from rag.schema.locator import Locator
from rag.schema.element import (ElementType, Lane, NormalizedElement, Provenance, Region,
                                ProvenanceSource, SourceRole)
from rag.structure.base import (DocumentStructure, NodeType, StructureNode,
                                StructureOrigin)


def el(eid: str, text: str = "", *, etype=ElementType.PARAGRAPH, table_html=None,
       page: int = 1, order: int = 0, bbox=None) -> NormalizedElement:  # bbox = Region (3f)
    return NormalizedElement(
        element_id=f"doc1::{eid}", document_id="doc1",
        element_type=etype, text=text or None, table_html=table_html,
        page_no=page, order_in_page=order, region=bbox,
        provenance=Provenance(
            sources=[ProvenanceSource(parsed_id="p1", parser_id="test",
                                      role=SourceRole.TEXT)],
            lane=Lane.TABLE if etype is ElementType.TABLE else Lane.PROSE,
            selection_rule="test"),
    )


@pytest.fixture
def node_and_struct():
    root = StructureNode(node_id="doc1::root", document_id="doc1",
                         node_type=NodeType.ROOT, level=0, order=0,
                         source=StructureOrigin.PDF_OUTLINE)
    node = StructureNode(node_id="doc1::n1", document_id="doc1",
                         node_type=NodeType.SECTION, title="섹션 A",
                         parent_id="doc1::root", level=1, order=0,
                         source=StructureOrigin.PDF_OUTLINE)
    struct = DocumentStructure(document_id="doc1", nodes=[root, node])
    return node, struct


# ── recursive ───────────────────────────────────────────────────────────
def test_recursive_respects_ceiling_where_flow_does_not(node_and_struct):
    """🔴 `flow` 와 갈리는 지점 — **요소 안쪽까지 들어가 자른다.**"""
    node, struct = node_and_struct
    long_one = el("e1", "문장이 이어진다. " * 300)          # 한 요소가 상한을 훌쩍 넘는다
    out = RecursiveChunker().chunk([long_one], struct, node, {"target_tokens": 128})
    assert len(out) > 1                                     # 쪼갰다
    assert all(c.token_count <= 128 * 2 for c in out)       # 보강분 감안해도 상한권이다


def test_recursive_keeps_separator_in_piece(node_and_struct):
    """문장부호를 버리면 의미가 바뀐다."""
    node, struct = node_and_struct
    out = RecursiveChunker().chunk([el("e1", "첫 문장이다. 둘째 문장이다. 셋째 문장이다.")],
                                   struct, node, {"target_tokens": 8, "min_tokens": 1})
    joined = "".join(c.content_raw for c in out)
    assert joined.count(".") == 3


def test_recursive_tracks_element_ids(node_and_struct):
    """조각이 어느 요소에서 왔는지 끊기면 lineage 가 거짓이 된다."""
    node, struct = node_and_struct
    out = RecursiveChunker().chunk([el("e1", "가" * 400), el("e2", "나" * 400)],
                                   struct, node, {"target_tokens": 64, "min_tokens": 1})
    seen = {e for c in out for e in c.lineage.element_ids}
    assert seen == {"doc1::e1", "doc1::e2"}


# ── whole ───────────────────────────────────────────────────────────────
def test_whole_makes_exactly_one_chunk(node_and_struct):
    node, struct = node_and_struct
    out = WholeChunker().chunk([el("e1", "가" * 100), el("e2", "나" * 100)],
                               struct, node, {})
    assert len(out) == 1 and out[0].lineage.element_ids == ["doc1::e1", "doc1::e2"]


def test_whole_does_not_split_over_ceiling_but_flags_it(node_and_struct):
    """**자르지 않겠다는 선언**이다. 넘은 것은 표시만 한다."""
    node, struct = node_and_struct
    out = WholeChunker().chunk([el("e1", "가" * 5000)], struct, node, {"max_tokens": 100})
    assert len(out) == 1
    assert out[0].metadata["over_max_tokens"] > 100


def test_whole_skips_empty(node_and_struct):
    node, struct = node_and_struct
    assert WholeChunker().chunk([el("e1", "   ")], struct, node, {}) == []


# ── record ──────────────────────────────────────────────────────────────
TABLE = ("<table><tr><th>지표</th><th>2025</th></tr>"
         "<tr><td>성장률</td><td>2.0 (+0.2)</td></tr>"
         "<tr><td>물가</td><td>1.9</td></tr></table>")


def test_record_one_chunk_per_row(node_and_struct):
    node, struct = node_and_struct
    out = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=TABLE)],
                                struct, node, {"attach_context": False})
    assert len(out) == 2                                   # 헤더행은 청크가 아니다


def test_record_repeats_header_on_every_row(node_and_struct):
    """🔴 본체다 — 안 붙이면 `2.0 (+0.2)` 이 무슨 지표인지 알 수 없다."""
    node, struct = node_and_struct
    out = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=TABLE)],
                                struct, node, {"attach_context": False})
    assert all("지표 | 2025" in c.content for c in out)
    assert "성장률 | 2.0 (+0.2)" in out[0].content


def test_record_can_turn_header_off(node_and_struct):
    node, struct = node_and_struct
    out = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=TABLE)],
                                struct, node, {"attach_context": False, "repeat_header": False})
    assert "지표 | 2025" not in out[0].content


def test_record_unescapes_html_entities(node_and_struct):
    """실물에서 발견 — `&lt;작성 총괄&gt;` 이 남으면 검색어와 안 맞는다."""
    node, struct = node_and_struct
    t = "<table><tr><th>구분</th></tr><tr><td>&lt;작성 총괄&gt;</td></tr></table>"
    out = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=t)],
                                struct, node, {"attach_context": False})
    assert "<작성 총괄>" in out[0].content and "&lt;" not in out[0].content


def test_record_without_th_keeps_first_row(node_and_struct):
    """`<th>` 가 없으면 첫 행을 헤더로 **추측하지 않는다** — 데이터가 조용히 사라진다."""
    node, struct = node_and_struct
    t = "<table><tr><td>가</td></tr><tr><td>나</td></tr></table>"
    out = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=t)],
                                struct, node, {"attach_context": False})
    assert len(out) == 2


def test_record_falls_back_to_text_when_not_a_table(node_and_struct):
    """못 판 것을 조용히 버리지 않는다.

    ▲ `element_type=TABLE` 인데 `table_html` 이 빈 경우는 **스키마가 이미 막는다** —
    그래서 이 fallback 이 실제로 걸리는 건 표가 아닌 요소가 record 레인에 온 경우다.
    """
    node, struct = node_and_struct
    out = RecordChunker().chunk([el("e1", "표가 아닌 본문")], struct, node,
                                {"attach_context": False})
    assert len(out) == 1 and "표가 아닌 본문" in out[0].content


# ── D-022: 출처·크기·순서 ───────────────────────────────────────────────
def test_token_measure_records_how_it_was_counted(node_and_struct):
    """🔴 벌거벗은 정수를 두면 **누가 센 것인지 사라진다.**"""
    node, struct = node_and_struct
    out = WholeChunker().chunk([el("e1", "가" * 100)], struct, node,
                               {"chars_per_token": 1.79})
    m = out[0].token_measure
    assert m.method == "estimated" and m.chars_per_token == 1.79
    assert m.estimator == "chars_per_token" and m.tokenizer_id is None


def test_token_measure_rejects_inconsistent_method():
    from rag.schema.chunk import TokenMeasure
    with pytest.raises(Exception):
        TokenMeasure(value=10, method="exact")            # tokenizer_id 없음
    with pytest.raises(Exception):
        TokenMeasure(value=10, method="estimated")        # estimator 없음


def test_provenance_is_first_class(node_and_struct):
    node, struct = node_and_struct
    out = WholeChunker().chunk([el("e1", "본문")], struct, node, {"run_id": "EXP-000.r01"})
    c = out[0]
    assert c.chunker_id == "whole" and c.chunker_version == "1"
    assert c.chunker_config_hash and len(c.chunker_config_hash) == 16
    assert c.run_id == "EXP-000.r01"
    assert c.structure_node_id == "doc1::n1"
    assert c.content_raw_hash


def test_config_hash_ignores_inputs_not_settings(node_and_struct):
    """`section_path` 는 **설정이 아니라 입력**이다 — 노드마다 해시가 달라지면 캐시가 죽는다."""
    node, struct = node_and_struct
    a = WholeChunker().chunk([el("e1", "본문")], struct, node,
                             {"section_path": ["A"], "max_tokens": 100})[0]
    b = WholeChunker().chunk([el("e1", "본문")], struct, node,
                             {"section_path": ["전혀 다른 섹션"], "max_tokens": 100})[0]
    assert a.chunker_config_hash == b.chunker_config_hash


def test_assign_document_order_is_deterministic(node_and_struct):
    from rag.chunkers import assign_document_order
    node, struct = node_and_struct
    cs = WholeChunker().chunk([el("e1", "가" * 50, page=3)], struct, node, {}) \
       + WholeChunker().chunk([el("e2", "나" * 50, page=1)], struct, node, {})
    once = assign_document_order(cs)
    twice = assign_document_order(list(reversed(cs)))
    assert [c.chunk_id for c in once] == [c.chunk_id for c in twice]
    assert [c.document_order for c in once] == [0, 1]
    assert once[0].span.page_start == 1          # 쪽 순서대로다


def test_run_id_does_not_pollute_config_hash(node_and_struct):
    """🔴 실증된 결함 — `run_id` 는 **provenance 용이지 캐시 identity 가 아니다** (D-022 ③).
    들어가면 같은 설정을 재실행할 때마다 캐시가 전부 미스난다."""
    node, struct = node_and_struct
    a = WholeChunker().chunk([el("e1", "본문")], struct, node,
                             {"max_tokens": 100, "run_id": "EXP-001.r01"})[0]
    b = WholeChunker().chunk([el("e1", "본문")], struct, node,
                             {"max_tokens": 100, "run_id": "EXP-001.r02"})[0]
    assert a.chunker_config_hash == b.chunker_config_hash
    assert a.run_id == "EXP-001.r01" and b.run_id == "EXP-001.r02"   # 기록은 남는다
    assert "run_id" not in a.chunker_config                          # 설정에는 없다


def test_stored_config_and_hash_have_same_target(node_and_struct):
    """저장한 config 와 해시 대상이 달라 **불일치 검증이 불가능했다.**"""
    from rag.schema.chunk import config_hash
    node, struct = node_and_struct
    c = WholeChunker().chunk([el("e1", "본문")], struct, node,
                             {"max_tokens": 100, "chars_per_token": 1.79})[0]
    assert config_hash(c.chunker_config) == c.chunker_config_hash


def test_lane_comes_from_router_not_strategy(node_and_struct):
    """**레인은 router 가 정한다** (D-017). `whole` 을 slide 에 쓰는 순간 하드코딩은 깨진다."""
    node, struct = node_and_struct
    out = WholeChunker().chunk([el("e1", "본문")], struct, node, {"lane": "table"})
    assert out[0].lane == Lane.TABLE
    assert WholeChunker().chunk([el("e2", "본문")], struct, node, {})[0].lane == Lane.PROSE


def test_lane_is_not_part_of_config_hash(node_and_struct):
    """레인은 **입력**이다 — upstream artifact 가 이미 갖고 있다."""
    node, struct = node_and_struct
    a = WholeChunker().chunk([el("e1", "본문")], struct, node, {"lane": "prose"})[0]
    b = WholeChunker().chunk([el("e1", "본문")], struct, node, {"lane": "table"})[0]
    assert a.chunker_config_hash == b.chunker_config_hash


def test_record_content_raw_is_the_row_not_the_rendering(node_and_struct):
    """🔴 헤더 반복은 **보강이지 원문이 아니다** — `repeat_header` 를 켜고 꺼도
    같은 행이면 `content_raw_hash` 가 같아야 한다."""
    node, struct = node_and_struct
    e = el("e1", etype=ElementType.TABLE, table_html=TABLE)
    on = RecordChunker().chunk([e], struct, node, {"attach_context": False})[0]
    off = RecordChunker().chunk([e], struct, node,
                                {"attach_context": False, "repeat_header": False})[0]
    assert on.content_raw == off.content_raw == "성장률 | 2.0 (+0.2)"
    assert on.content_raw_hash == off.content_raw_hash
    assert "지표 | 2025" in on.content and "지표 | 2025" not in off.content


# ── 표 직렬화 정본 — 비교축 오염 제거 ───────────────────────────────────
def test_table_serialization_has_one_source_of_truth(node_and_struct):
    """🔴 **`block` 과 `record` 가 같은 규칙을 써야** 두 전략 비교가
    *입도 차이*만 남는다. 하나는 HTML 째, 하나는 벗긴 채면 무엇 때문에 달라졌는지 모른다."""
    node, struct = node_and_struct
    e = el("e1", etype=ElementType.TABLE, table_html=TABLE)
    b = BlockChunker().chunk([e], struct, node, {"attach_context": False})[0]
    r = RecordChunker().chunk([e], struct, node, {"attach_context": False})[0]
    for c in (b, r):
        assert "<table" not in c.content and "<tr" not in c.content and "<th" not in c.content
        assert "<u>" not in c.content
    # 같은 셀 구분자를 쓴다
    assert "지표 | 2025" in b.content and "지표 | 2025" in r.content


def test_table_serialization_preserves_structure():
    """행·셀 경계와 숫자가 보존돼야 한다 — 뭉치면 값이 어느 열인지 사라진다."""
    from rag.chunkers.table_text import parse_rows, serialize
    out = serialize(TABLE)
    assert out.splitlines() == ["지표 | 2025", "성장률 | 2.0 (+0.2)", "물가 | 1.9"]
    rows = parse_rows(TABLE)
    assert rows[0][0] is True and rows[1][0] is False      # 헤더 판정
    assert rows[1][1] == ["성장률", "2.0 (+0.2)"]           # 셀 분리 · 숫자 보존


def test_table_serialization_unescapes_entities():
    from rag.chunkers.table_text import serialize
    t = "<table><tr><td>&lt;작성 총괄&gt;</td><td>&amp;</td></tr></table>"
    assert serialize(t) == "<작성 총괄> | &"


def test_non_table_html_is_not_silently_dropped():
    """행이 안 잡히면 **빈 문자열이 아니라 태그 벗긴 원문**을 돌려준다."""
    from rag.chunkers.table_text import serialize
    assert serialize("<div><u>제목</u> 본문</div>") == "제목 본문"
    assert serialize("") == ""


# ── 조용히 틀리는 자리 (전수 점검 3단계, 2026-09-17) ──────────────────────
def test_document_order_survives_two_digit_ids_without_bbox(node_and_struct):
    """🔴 **실증된 결함** — 좌표 없는 포맷에서 문서 순서가 **사전순으로 뒤집혔다.**

    정렬 키는 `(page_start, top, external_ref, chunk_id)` 인데, bbox 가 없으면
    `top` 이 전부 `0.0` 이고 md 는 `page_no=1` 로 `page_start` 도 전부 동률이다.
    그러면 **꼬리 문자열이 순서를 정한다** — `e1 e10 e11 e12 e2 …`.

    이걸 `refiners/base.py` 의 `_require_order()` 는 **못 잡는다**: order 는
    0..N-1 로 유일하고 정렬돼 있으니 관문을 통과하고, `adjacent_merge` 가 파편을
    **사전순 다음** 청크에 붙인다. 조용히 틀린다.

    ▲ 기존 결정성 테스트는 청크 2개를 **다른 쪽**에 뒀기 때문에 못 잡았고,
    toy 코퍼스는 문서당 element 가 8개(한 자리)라 사전순 = 숫자순이었다.
    **두 자리를 넘겨야 드러난다.**
    """
    from rag.chunkers import assign_document_order
    node, struct = node_and_struct
    src = [f"e{i}" for i in range(1, 13)]
    cs = [BlockChunker().chunk([el(e, f"본문 {e}", etype=ElementType.FIGURE)],
                               struct, node, {})[0] for e in src]
    got = [c.chunk_id.split("::")[-1] for c in assign_document_order(cs)]
    assert got == src, f"문서 순서가 뒤집혔다: {got}"


def test_natural_key_orders_numerically():
    """`natural_key` 자체의 계약 — 숫자 자리는 숫자로 비교한다."""
    from rag.chunkers import natural_key
    assert sorted(["e10", "e2", "e1"], key=natural_key) == ["e1", "e2", "e10"]
    assert sorted(["block:10", "block:2"], key=natural_key) == ["block:2", "block:10"]
    # 숫자가 없어도 터지지 않는다
    assert sorted(["b", "a"], key=natural_key) == ["a", "b"]


def test_block_keeps_chunks_that_have_no_original_text(node_and_struct):
    """🔴 **실증된 결함** — 원문 없는 figure 가 소리 없이 색인됐다 (실측 7/280).

    `compose` 가 breadcrumb `[섹션경로]` 를 항상 앞에 붙이므로 `content` 는 절대
    비지 않고, `if not content.strip(): continue` 가드는 **한 번도 발동하지 않는다.**

    **그래도 여기서 거르지 않는다** — 그 청크들은 `description`(VLM 생성문)을 가진
    figure 이고 §3 이 별도 표현으로 살린다. 청크는 비싸고 적격성은 싸다 (P-014).
    판정은 축 ⑥ 이 한다 — `test_representations.py` 가 잰다.
    """
    node, struct = node_and_struct
    empty = el("e5", "", etype=ElementType.FIGURE)        # 로고 — 원문이 없다
    filled = el("e6", "본문이 있다", etype=ElementType.FIGURE)
    out = BlockChunker().chunk([empty, filled], struct, node, {})
    assert len(out) == 2                                   # 🔴 버리지 않는다
    assert out[0].content.strip()                          # content 는 breadcrumb 으로 안 빈다
    assert not out[0].content_raw.strip()                  # 원문은 실제로 비어 있다
    # ▲ 한때 여기 `no_raw_content` 표시를 확인했는데 **걷어냈다** — 적격성이
    # `content_raw` 에서 직접 판정하므로 읽는 쪽이 없는 중복 상태였다


def test_block_falls_back_to_reading_order_when_there_is_no_bbox(node_and_struct):
    """P0-5 — 근접 기준이 bbox **하나뿐**이던 결함을 닫았다.

    `[실측 2026-09-17]` 좌표 없는 포맷(md·DOCX·PPTX·HTML)에서 `find_context` 는 예외도 경고도 없이
    빈 목록을 줬고, 그 사실을 `context_scope="unmeasured:no_bbox"` 로만 남겼다. 지금은 좌표가 없으면
    **같은 섹션 안의 읽기 순서 인접**(`order_in_page` 거리 ≤ 1)으로 붙이고 `context_scope="order"` 로
    남긴다. 좌표가 있으면 bbox 경로 그대로다 — R4 청크가 안 바뀌는 이유.
    """
    node, struct = node_and_struct
    box = lambda t, b: Region(locator=Locator(unit="page", index=1), coordinate_space="test.frame",
                              x0=0.0, top=t, x1=200.0, bottom=b)
    cap = el("e2", "<국내 성장률 전망>", etype=ElementType.CAPTION, bbox=box(310, 330), order=1)

    with_box = BlockChunker().chunk(
        [el("e1", "1.9 2.0", etype=ElementType.FIGURE, bbox=box(100, 300), order=0)],
        struct, node, {"context_pool": [cap]})[0]
    assert with_box.metadata["context_scope"] == "bbox"
    assert with_box.metadata["context_element_count"] == 1

    # 좌표 없음 · 바로 다음 순서 → order 경로로 붙는다
    cap_nobox = el("e2", "<국내 성장률 전망>", etype=ElementType.CAPTION, order=1)
    near = BlockChunker().chunk(
        [el("e1", "1.9 2.0", etype=ElementType.FIGURE, order=0)],
        struct, node, {"context_pool": [cap_nobox]})[0]
    assert near.metadata["context_scope"] == "order"
    assert near.metadata["context_element_count"] == 1
    assert "<국내 성장률 전망>" in near.content

    # 좌표 없음 · 멀리 있는 캡션 → 안 붙는다. 그래도 scope 는 "order" — **잰 것이다**, 못 잰 게 아니다
    far = BlockChunker().chunk(
        [el("e1", "1.9 2.0", etype=ElementType.FIGURE, order=0)],
        struct, node, {"context_pool": [el("e9", "다른 그림 캡션", etype=ElementType.CAPTION, order=7)]})[0]
    assert far.metadata["context_scope"] == "order"
    assert far.metadata["context_element_count"] == 0


# ── P0-6 ⑥b — record 행 청크도 caption 을 헤더로 든다 ────────────────────────────────────
def test_record_repeats_caption_with_header(node_and_struct):
    """행 하나만 보면 무슨 표인지 모른다 — 헤더를 반복하듯 caption 도 반복한다(`repeat_header`)."""
    from rag.chunkers.strategies.record import RecordChunker
    from rag.chunkers.table_text import CAPTION_PREFIX
    node, struct = node_and_struct
    html = ("<table><caption>단위: 만명</caption><tr><th>구분</th><th>A</th></tr>"
            "<tr><td>값1</td><td>12</td></tr><tr><td>값2</td><td>13</td></tr></table>")
    rows = RecordChunker().chunk([el("e1", etype=ElementType.TABLE, table_html=html)], struct, node,
                                 {"repeat_header": True})
    assert len(rows) == 2
    for r in rows:
        assert f"{CAPTION_PREFIX}단위: 만명" in r.content
        assert "구분 | A" in r.content
        assert r.content_raw in ("값1 | 12", "값2 | 13")          # 원문 행은 가공 없이

