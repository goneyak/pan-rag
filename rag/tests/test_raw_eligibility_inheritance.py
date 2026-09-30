"""`raw` 표현은 **본문 판정을 약화시킬 수 없다** (P0-1 · 2026-09-28).

🔴 **왜** — `raw_representation()` 은 본문을 **복제**한다. 본문이 규칙으로 빠졌는데 그 복제가
`INDEXABLE` 이 되면 **규칙을 우회하는 경로**가 생긴다:
*청크에서 제외 → raw 표현으로 부활 → candidate → 색인.*
그건 `IndexCandidate` 를 배선한 이유(적격성을 **계약으로 집행**)를 무력화한다.

▲ **생성 표현은 독립 판단한다** — figure 본문이 `NO_SEARCH_PATH` 여도 그 VLM 설명은
`INDEXABLE` 일 수 있다. **그게 표현 층의 존재 이유다.** 두 규칙을 같이 고정한다.

▲ 이 규칙을 넣어도 **R4 카디널리티는 안 바뀐다** — 그 청크 집합은 본문 판정이 101/101
전부 `indexable` 이다(실측). **그래서 Phase 1 의 "동작 불변" 을 깨지 않고 지금 닫았다.**
"""
from __future__ import annotations

from rag.representations import (RulesEligibility, build_candidates,
                                 raw_representation)
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure
from rag.schema.element import ElementType, Lane
from rag.schema.representation import (ChunkRepresentation, EligibilityOutcome,
                                       RepresentationKind)


def _chunk(cid: str, content: str, etype: ElementType, lane: Lane) -> Chunk:
    """▲ 픽스처는 `test_contract_smoke.py` 의 통과본에서 가져왔다 — 추측으로 맞추지 않는다."""
    body = content or "(빈 본문 자리)"
    return Chunk(
        chunk_id=cid, document_id="d1", content=body,
        content_raw=content or None, element_type=etype, lane=lane,
        chunker_id="block", chunker_config={"max_chars": 3000},
        span=Span(page_start=1, page_end=1),
        doc_type="report", edition="2026-01",
        token_measure=TokenMeasure(value=3, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79),
        char_count=len(body),
        lineage=Lineage(raw_document_id="d1", parsed_ids=["d1::p::v1"],
                        element_ids=[f"{cid}-e"]))


def test_header_chunk_cannot_be_revived_by_its_raw_representation():
    """🔴 **규칙 우회 경로를 막는다** — 이게 없으면 header 가 색인에 들어간다."""
    c = _chunk("h1", "머리말", ElementType.HEADER, Lane.PROSE)
    reps = [raw_representation(c)]
    verdicts = RulesEligibility().judge([c], reps, {})
    rep_v = [v for v in verdicts if v.representation_id is not None]
    assert len(rep_v) == 1
    assert rep_v[0].outcome is EligibilityOutcome.EXCLUDED_BY_RULE
    assert "상속" in rep_v[0].reason
    cands, counts = build_candidates(reps, verdicts)
    assert cands == [] and counts["candidates"] == 0


def test_indexable_body_still_yields_a_candidate():
    """상속 규칙이 **정상 경로를 막지 않는다** — R4 불변의 근거다."""
    c = _chunk("p1", "본문이 있다", ElementType.PARAGRAPH, Lane.PROSE)
    reps = [raw_representation(c)]
    verdicts = RulesEligibility().judge([c], reps, {})
    cands, counts = build_candidates(reps, verdicts)
    assert len(cands) == 1 and counts["candidates"] == 1


def test_generated_representation_is_judged_independently():
    """▲ **생성 표현은 본문 판정을 안 따른다.**

    본문 없는 figure 는 `NO_SEARCH_PATH` 지만, 그 설명은 **검색 경로를 새로 만든다**.
    이걸 상속시키면 도표가 영원히 검색 불가가 되고, 그건 표현 층을 만든 이유를 지운다.
    """
    c = _chunk("f1", "", ElementType.FIGURE, Lane.FIGURE)
    raw = raw_representation(c)
    desc = ChunkRepresentation(
        chunk_id=c.chunk_id, representation_id=f"{c.chunk_id}::rep::description",
        kind=RepresentationKind.DESCRIPTION, text="막대 그래프: 매출 추이",
        generated=True, generated_by="vlm/x", source_element_ids=["f1-e"],
        enricher_id="desc", enricher_version="1")
    verdicts = RulesEligibility().judge([c], [raw, desc], {})
    by_rid = {v.representation_id: v for v in verdicts if v.representation_id}
    assert by_rid[desc.representation_id].outcome is EligibilityOutcome.INDEXABLE, \
        "생성 표현이 본문 판정을 상속하면 도표가 영원히 검색 불가가 된다"
    cands, _ = build_candidates([raw, desc], verdicts)
    kinds = {c.representation_kind for c in cands}
    assert "description" in kinds


def test_generated_can_be_turned_off_by_config():
    """`allow_generated=False` 면 생성 표현은 **규칙으로** 빠진다 — 결함이 아니다."""
    c = _chunk("f2", "", ElementType.FIGURE, Lane.FIGURE)
    desc = ChunkRepresentation(
        chunk_id=c.chunk_id, representation_id=f"{c.chunk_id}::rep::description",
        kind=RepresentationKind.DESCRIPTION, text="설명", generated=True,
        generated_by="vlm/x", source_element_ids=["f2-e"],
        enricher_id="desc", enricher_version="1")
    verdicts = RulesEligibility().judge([c], [desc], {"allow_generated": False})
    rep_v = [v for v in verdicts if v.representation_id is not None]
    assert rep_v[0].outcome is EligibilityOutcome.EXCLUDED_BY_RULE
