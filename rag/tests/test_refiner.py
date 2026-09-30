"""정제 단계 계약 (D-020).

**무엇을 재는가** — overlap 이 "붙는다" 가 아니라 **무엇을 안 건드리는가**를 주로 잰다.
겹침이 `span`·`lineage` 를 오염시키면 근거 추적이 조용히 틀린다. 그게 가장 비싼 실패다.
"""

from __future__ import annotations

import pytest

from rag import registry
from rag.refiners.overlap import OverlapRefiner
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure, content_hash
from rag.schema.element import ElementType, Lane


_ORDER = {}


def mk(cid: str, text: str, *, lane=Lane.PROSE, section=("A",), page=1,
       order: int | None = None) -> Chunk:
    """테스트용 최소 청크. 필드가 많아 헬퍼로 뺀다."""
    if order is None:
        order = _ORDER[cid] = _ORDER.get(cid, len(_ORDER))
    return Chunk(
        chunk_id=cid, document_id="doc1", document_order=order,
        content=text, content_raw=text,
        element_type=ElementType.PARAGRAPH, lane=lane,
        chunker_id="flow", chunker_config={},
        span=Span(page_start=page, page_end=page),
        section_path=list(section),
        token_measure=TokenMeasure(value=max(1, len(text) // 2), method="estimated",
                                   estimator="chars_per_token", chars_per_token=2.0),
        char_count=len(text), content_raw_hash=content_hash(text),
        lineage=Lineage(raw_document_id="doc1", parsed_ids=["p1"], element_ids=[cid]),
    )


def test_registry_has_refiner_kind():
    """`refiner` 종류가 없으면 Spec 이 정제를 가리킬 수 없다."""
    registry.load_builtins()          # 안 부르면 빈 표다 — 이 함정이 실제로 있었다
    assert "overlap" in registry.available()["refiner"]


def test_zero_overlap_is_identity():
    """꺼져 있으면 **원본 객체 그대로** 돌려준다. 조용히 재생성하지 않는다."""
    chunks = [mk("c1", "가나다라"), mk("c2", "마바사아")]
    out = OverlapRefiner().refine(chunks, {"overlap_tokens": 0})
    assert out == chunks


def test_tail_is_prepended_and_counts_match():
    chunks = [mk("c1", "첫 청크의 본문이다. 꼬리 문장."), mk("c2", "둘째 청크 본문.")]
    out = OverlapRefiner().refine(chunks, {"overlap_tokens": 8})
    assert out[0].content == chunks[0].content          # 첫 청크는 앞이 없다
    assert out[1].content.endswith("둘째 청크 본문.")
    assert out[1].content != chunks[1].content
    # char_count 는 validator 가 검사한다 — 여기까지 왔으면 이미 통과한 것
    assert out[1].char_count == len(out[1].content)


def test_does_not_touch_raw_span_lineage():
    """🔴 겹침은 검색용이지 **근거가 아니다.**"""
    chunks = [mk("c1", "앞 청크 본문입니다.", page=3), mk("c2", "뒤 청크 본문.", page=4)]
    out = OverlapRefiner().refine(chunks, {"overlap_tokens": 8})
    assert out[1].content_raw == chunks[1].content_raw
    assert out[1].span == chunks[1].span                # 쪽 범위를 안 넓힌다
    assert out[1].lineage == chunks[1].lineage          # 빌려온 것이지 담은 게 아니다


def test_skips_non_prose_lanes():
    """표에 앞 청크 꼬리가 들어가면 의미가 깨진다."""
    chunks = [mk("c1", "앞 산문 본문."), mk("c2", "<table>...</table>", lane=Lane.TABLE)]
    out = OverlapRefiner().refine(chunks, {"overlap_tokens": 8})
    assert out[1].content == chunks[1].content


def test_section_boundary_is_respected_by_default():
    """다른 주제의 꼬리는 보험이 아니라 오염이다."""
    chunks = [mk("c1", "A 섹션 본문.", section=("A",)),
              mk("c2", "B 섹션 본문.", section=("B",))]
    assert OverlapRefiner().refine(chunks, {"overlap_tokens": 8})[1].content == chunks[1].content
    # 켜면 넘는다
    crossed = OverlapRefiner().refine(chunks, {"overlap_tokens": 8, "cross_section": True})
    assert crossed[1].content != chunks[1].content


def test_metadata_records_what_happened():
    """조용히 바꾸지 않는다 — 무엇이 얼마나 붙었는지 남는다."""
    chunks = [mk("c1", "앞 청크의 긴 본문 문장이다."), mk("c2", "뒤 청크.")]
    out = OverlapRefiner().refine(chunks, {"overlap_tokens": 8})
    rec = out[1].refinement_history[0]
    assert rec.refiner_id == "overlap" and rec.version == "1"
    assert rec.details["overlap_chars"] > 0


def test_tail_snaps_to_boundary():
    """단어 중간을 끊으면 겹침이 노이즈가 된다."""
    tail = OverlapRefiner._tail("첫째문장이다 둘째문장이다 셋째문장이다", 10)
    assert not tail.startswith("장이다") or " " not in tail   # 경계 뒤부터 시작한다
    assert tail in "첫째문장이다 둘째문장이다 셋째문장이다"


# ── adjacent_merge (D-020 둘째 부품) ────────────────────────────────────
from rag.refiners.adjacent_merge import AdjacentMergeRefiner  # noqa: E402


def test_merge_is_forward_not_backward():
    """🔴 파편은 대개 **섹션 제목**이다. 앞에 붙이면 이전 섹션 안에 들어간다."""
    prev = mk("c1", "앞 섹션의 마지막 본문이다." * 4, section=("A",))
    frag = mk("c2", "2. 거시경제 전망", section=("B",))
    nxt = mk("c3", "성장률은 다음과 같이 전망된다." * 4, section=("B",))
    out = AdjacentMergeRefiner().refine([prev, frag, nxt], {"min_tokens": 32})
    assert len(out) == 2
    assert out[0].content == prev.content                 # 앞 섹션은 안 건드렸다
    assert out[1].content.startswith("2. 거시경제 전망")   # 다음 청크 앞에 들어갔다


def test_merge_combines_span_and_lineage():
    """overlap 과 **반대다** — 빌린 게 아니라 담았으므로 근거를 합친다."""
    frag = mk("c1", "1. 주요 여건 점검", page=18)
    nxt = mk("c2", "경제성장률은 다음과 같다." * 4, page=19)
    out = AdjacentMergeRefiner().refine([frag, nxt], {"min_tokens": 32})
    assert out[0].span.page_start == 18 and out[0].span.page_end == 19
    assert out[0].lineage.element_ids == ["c1", "c2"]
    assert out[0].chunk_id == "c2"                        # 정체는 본문 청크가 유지한다
    assert out[0].refinement_history[0].details["merged_chunk_id"] == "c1"
    assert out[0].document_order == min(c.document_order for c in [frag, nxt])


def test_merge_refuses_across_sections():
    """오병합은 설정이 아니라 **규칙으로** 막는다 — 끌 수 없다."""
    frag = mk("c1", "짧은 조각", section=("A",))
    nxt = mk("c2", "다른 섹션 본문이다." * 5, section=("B",))
    out = AdjacentMergeRefiner().refine([frag, nxt], {"min_tokens": 32})
    assert len(out) == 2                                   # 억지로 합치지 않는다


def test_merge_never_touches_table_or_figure():
    frag = mk("c1", "짧은 도표 조각", lane=Lane.FIGURE)
    nxt = mk("c2", "산문 본문이다." * 6, lane=Lane.PROSE)
    out = AdjacentMergeRefiner().refine([frag, nxt], {"min_tokens": 32})
    assert len(out) == 2 and out[0].lane == Lane.FIGURE


def test_merge_folds_consecutive_fragments_in_one_pass():
    """파편이 연달아 있어도 한 번에 접힌다 — 뒤에서부터 순회하기 때문."""
    a, b = mk("c1", "1. 제목"), mk("c2", "1.1 소제목")
    body = mk("c3", "본문이 여기서 시작된다." * 5)
    out = AdjacentMergeRefiner().refine([a, b, body], {"min_tokens": 32})
    assert len(out) == 1
    assert out[0].content.startswith("1. 제목\n1.1 소제목")


def test_merge_leaves_trailing_fragment_alone():
    """붙일 다음 청크가 없으면 그대로 남긴다. 억지로 앞에 붙이지 않는다."""
    body = mk("c1", "본문이 충분히 길게 이어진다." * 6)   # 파편이 아니어야 한다
    frag = mk("c2", "끝 조각")
    out = AdjacentMergeRefiner().refine([body, frag], {"min_tokens": 32})
    assert len(out) == 2 and out[1].content == frag.content


def test_merge_does_not_duplicate_breadcrumb():
    """같은 section_path 면 보강 breadcrumb 가 같다 — 두 번 들어가면 안 된다."""
    def tm(v):
        return TokenMeasure(value=v, method="estimated",
                            estimator="chars_per_token", chars_per_token=2.0)
    frag = Chunk(**{**mk("c1", "x", order=0).model_dump(),
                    "content": "[A] 1. 제목", "content_raw": "1. 제목",
                    "char_count": len("[A] 1. 제목"), "token_measure": tm(5)})
    nxt = Chunk(**{**mk("c2", "y", order=1).model_dump(),
                   "content": "[A] 본문이다." * 5, "content_raw": "본문이다." * 5,
                   "char_count": len("[A] 본문이다." * 5), "token_measure": tm(40)})
    out = AdjacentMergeRefiner().refine([frag, nxt], {"min_tokens": 32})
    assert out[0].content.count("[A]") == 5      # nxt 쪽 것만 남는다 (frag 의 [A] 는 안 는다)
    assert out[0].content.startswith("1. 제목")


# ── D-022 ①: 순서 미부여를 실행 전에 막는다 ────────────────────────────
def test_order_dependent_refiner_fails_fast_when_order_unassigned():
    """🔴 **문서 경고로는 못 막는다.** `assign_document_order()` 를 안 부르면 전부 0 이고,
    그 입력에 정제를 돌리면 엉뚱한 청크에 붙는다 — 조용히."""
    a = mk("z1", "짧은 조각", order=0)
    b = mk("z2", "본문이 이어진다." * 6, order=0)      # 둘 다 0 = 순서 미부여
    for refiner, cfg in [(AdjacentMergeRefiner(), {"min_tokens": 32}),
                         (OverlapRefiner(), {"overlap_tokens": 8})]:
        with pytest.raises(ValueError, match="document_order must be assigned"):
            refiner.refine([a, b], cfg)


def test_duplicate_order_is_rejected():
    """순서가 비결정적이면 결과도 비결정적이다."""
    cs = [mk("y1", "가" * 40, order=0), mk("y2", "나" * 40, order=1),
          mk("y3", "다" * 40, order=1)]
    with pytest.raises(ValueError, match="중복 order"):
        AdjacentMergeRefiner().refine(cs, {"min_tokens": 32})


def test_order_check_is_per_document():
    """문서가 다르면 order 가 겹쳐도 정상이다 — 한 목록에 여러 문서가 올 수 있다."""
    a = mk("w1", "가" * 40, order=0)
    b = Chunk(**{**mk("w2", "나" * 40, order=0).model_dump(),   # doc2 의 0
                 "document_id": "doc2",
                 "lineage": Lineage(raw_document_id="doc2", parsed_ids=["p1"],
                                    element_ids=["w2"])})
    c = Chunk(**{**mk("w3", "다" * 40, order=1).model_dump(),   # doc2 의 1 — 문서 안에서는 정렬돼 있다
                 "document_id": "doc2",
                 "lineage": Lineage(raw_document_id="doc2", parsed_ids=["p1"],
                                    element_ids=["w3"])})
    AdjacentMergeRefiner().refine([a, b, c], {"min_tokens": 32})   # 안 터진다


def test_single_chunk_is_exempt():
    """청크가 하나면 순서가 의미 없다."""
    OverlapRefiner().refine([mk("v1", "본문")], {"overlap_tokens": 8})


def test_unsorted_input_is_rejected():
    """🔴 **부여됐다고 정렬된 게 아니다.** 실증된 결함 — order [2,1,0] 을 주면
    파편이 order 상 다음이 아니라 **리스트상 다음**에 붙었다."""
    a, frag, b = mk("s1", "가" * 100, order=0), mk("s2", "제목", order=1), mk("s3", "나" * 100, order=2)
    with pytest.raises(ValueError, match="must be sorted by document_order"):
        AdjacentMergeRefiner().refine([b, frag, a], {"min_tokens": 32})


def test_refiner_does_not_silently_sort():
    """**여기서 정렬하지 않는다** — upstream 이 순서를 깬 버그를 숨기게 된다."""
    cs = [mk("t2", "나" * 100, order=1), mk("t1", "가" * 100, order=0)]
    with pytest.raises(ValueError):
        OverlapRefiner().refine(cs, {"overlap_tokens": 8})


def test_merge_refuses_across_structure_nodes():
    """제목 문자열이 우연히 같은 **다른 노드**를 합치지 않는다."""
    frag = Chunk(**{**mk("u1", "짧은 조각", order=0).model_dump(),
                    "structure_node_id": "doc1::n1"})
    nxt = Chunk(**{**mk("u2", "본문이 이어진다." * 6, order=1).model_dump(),
                   "structure_node_id": "doc1::n2"})     # 같은 section_path, 다른 노드
    out = AdjacentMergeRefiner().refine([frag, nxt], {"min_tokens": 32})
    assert len(out) == 2


# ── content_raw invariant — 폴백을 남기지 않는다 ────────────────────────
def _no_raw(cid: str, text: str, order: int) -> Chunk:
    return Chunk(**{**mk(cid, text, order=order).model_dump(), "content_raw": None})


def test_overlap_requires_content_raw():
    """🔴 `content_raw or content` 로 물러서면 **이미 붙은 겹침이 전파된다.**"""
    cs = [_no_raw("r1", "첫 청크 본문입니다.", 0), _no_raw("r2", "둘째 청크.", 1)]
    with pytest.raises(ValueError, match="content_raw is required"):
        OverlapRefiner().refine(cs, {"overlap_tokens": 8})


def test_adjacent_merge_requires_content_raw():
    """보강 breadcrumb 중복을 피하려면 원문이 있어야 한다."""
    cs = [_no_raw("r3", "짧은 조각", 0), _no_raw("r4", "본문이 이어진다." * 6, 1)]
    with pytest.raises(ValueError, match="content_raw is required"):
        AdjacentMergeRefiner().refine(cs, {"min_tokens": 32})


def test_normal_chunks_still_work_after_invariant():
    """정상 입력은 그대로 돈다 — 관문이 기존 동작을 바꾸지 않는다."""
    cs = [mk("r5", "첫 청크 본문입니다.", order=0), mk("r6", "둘째 청크 본문.", order=1)]
    out = OverlapRefiner().refine(cs, {"overlap_tokens": 8})
    assert out[1].content != cs[1].content and out[0].content == cs[0].content

    frag, body = mk("r7", "1. 제목", order=0), mk("r8", "본문이 이어진다." * 6, order=1)
    merged = AdjacentMergeRefiner().refine([frag, body], {"min_tokens": 32})
    assert len(merged) == 1 and merged[0].content.startswith("1. 제목")
