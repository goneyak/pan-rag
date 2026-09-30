"""§3 표현 sidecar — 축 ③⑥ 계약.

**무엇을 재는가** — *"도표가 검색된다"* 가 아니라 **"생성문이 원문인 척하지 않는다"** 다.
전자는 텍스트를 아무 데나 넣어도 통과하고, 후자가 RUNBOOK §3 게이트의 본문이다.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag import registry
from rag.representations import (DescriptionEnricher, RulesEligibility,
                                 has_search_path, unreachable)
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure, content_hash
from rag.schema.element import (ElementType, Lane, NormalizedElement, Provenance,
                                ProvenanceSource, SourceRole)
from rag.schema.representation import (ChunkRepresentation, EligibilityOutcome,
                                       RepresentationKind)


def el(eid: str, *, text: str = "", desc: str | None = None,
       src: str | None = None) -> NormalizedElement:
    return NormalizedElement(
        element_id=f"D1::{eid}", document_id="D1", unit="page", page_no=1, order_in_page=0,
        element_type=ElementType.FIGURE, text=text or None,
        description=desc, description_source=src,
        provenance=Provenance(lane=Lane.FIGURE, sources=[
            ProvenanceSource(parsed_id="p1", parser_id="test", role=SourceRole.VLM)]))


def chunk(cid: str, *, raw: str = "", etype=ElementType.FIGURE) -> Chunk:
    # `content` 는 breadcrumb 보강본이다 — 원문이 비어도 안 빈다. 그게 §3 이 푸는 문제다
    content = f"[섹션]\n{raw}".strip() if raw else "[섹션]"
    return Chunk(
        chunk_id=f"D1::{cid}", document_id="D1", content=content,
        content_raw=raw, element_type=etype, lane=Lane.FIGURE,
        chunker_id="block", chunker_config={}, structure_node_id="D1::root",
        span=Span(unit="page", page_start=1, page_end=1),
        token_measure=TokenMeasure(value=1, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79),
        char_count=len(content), content_raw_hash=content_hash(raw),
        lineage=Lineage(raw_document_id="D1", parsed_ids=["p1"], element_ids=[f"D1::{cid}"]))


def test_registry_has_stage3_kinds():
    """슬롯이 비어 있으면 Spec 이 §3 을 가리킬 수 없다. `load_builtins()` 를 안 부르면 빈 표다."""
    registry.load_builtins()
    avail = registry.available()
    assert "description" in avail["enricher"]
    assert "rules" in avail["eligibility"]


# ── 생성물 표시 — RUNBOOK §3 게이트의 본문 ──────────────────────────────
def test_generated_representation_must_declare_its_source():
    """🔴 표시 없는 생성문은 **원문인 척 인용된다.** 스키마가 막는다."""
    with pytest.raises(ValidationError, match="생성물이다"):
        ChunkRepresentation(chunk_id="c", representation_id="r",
                            kind=RepresentationKind.DESCRIPTION, text="x",
                            generated=False, enricher_id="e")


def test_generated_representation_must_carry_a_locator():
    """🔴 생성문이 검색에 걸려도 **인용은 원본을 가리켜야** 한다.
    없으면 "검색은 됐는데 문서 어디인지 못 댄다" 가 된다."""
    with pytest.raises(ValidationError, match="source_element_ids"):
        ChunkRepresentation(chunk_id="c", representation_id="r",
                            kind=RepresentationKind.DESCRIPTION, text="x",
                            generated=True, generated_by="vlm/m", enricher_id="e")


def test_enricher_moves_description_into_search_without_touching_the_body():
    """**합치지 않고 따로 낸다** (D-015). 청크 본문은 그대로여야 한다 —
    건드리면 `content_raw_hash` 가 바뀌어 임베딩 캐시·회귀 비교가 무효가 된다."""
    c = chunk("e5")                                     # 원문 없는 도표
    elements = {"D1::e5": el("e5", desc="A circular emblem", src="vlm/m")}
    before = (c.content, c.content_raw, c.content_raw_hash)
    reps = DescriptionEnricher().enrich([c], elements, {})

    assert len(reps) == 1
    r = reps[0]
    assert r.text == "A circular emblem"
    assert r.generated is True and r.generated_by == "vlm/m"
    assert r.source_element_ids == ["D1::e5"]           # 인용은 원본 figure
    assert (c.content, c.content_raw, c.content_raw_hash) == before   # 🔴 본문 불변


def test_enricher_skips_chunks_that_already_have_a_body():
    """본문이 있는데 설명까지 색인하면 **같은 청크가 두 벌로 걸려 자기와 경쟁한다.**
    기본은 끈 채로 두고, 재보고 켠다."""
    c = chunk("e6", raw="본문이 있다")
    elements = {"D1::e6": el("e6", text="본문이 있다", desc="설명도 있다", src="vlm/m")}
    assert DescriptionEnricher().enrich([c], elements, {}) == []
    assert len(DescriptionEnricher().enrich([c], elements,
                                            {"only_when_body_empty": False})) == 1


# ── 적격성 — 뺀 것과 못 찾게 된 것을 가른다 ──────────────────────────────
def test_rule_exclusion_is_not_counted_as_loss():
    """🔴 **실증된 거짓 수** `[2026-09-17]` — `indexable=False` 를 한 수로 세니
    규칙으로 뺀 머리말·꼬리말 **56개가 손실로 잡혔다.** 둘은 정반대다."""
    head = chunk("e11", raw="1페이지", etype=ElementType.HEADER)
    verdicts = RulesEligibility().judge([head], [], {})
    body = [v for v in verdicts if v.representation_id is None][0]
    assert body.outcome is EligibilityOutcome.EXCLUDED_BY_RULE   # 설계대로다
    assert unreachable([head.chunk_id], verdicts) == []          # 🔴 손실이 아니다


def test_chunk_with_no_body_and_no_representation_is_unreachable():
    """🔴 게이트가 잡아야 할 진짜 결함 — 색인에 들어가는데 **아무것도 못 찾게 한다.**"""
    c = chunk("e9")
    verdicts = RulesEligibility().judge([c], [], {})
    assert unreachable([c.chunk_id], verdicts) == [c.chunk_id]
    assert not has_search_path(c.chunk_id, verdicts)


def test_representation_gives_a_bodyless_chunk_its_search_path():
    """§3 이 푸는 문제 그 자체 — 원문 없는 도표가 **표현을 통해** 검색된다."""
    c = chunk("e5")
    elements = {"D1::e5": el("e5", desc="A circular emblem", src="vlm/m")}
    reps = DescriptionEnricher().enrich([c], elements, {})
    verdicts = RulesEligibility().judge([c], reps, {})

    assert unreachable([c.chunk_id], verdicts) == []
    assert has_search_path(c.chunk_id, verdicts)
    body = [v for v in verdicts if v.representation_id is None][0]
    assert body.outcome is EligibilityOutcome.EXCLUDED_BY_RULE   # 본문 자체는 여전히 부적격
    rep = [v for v in verdicts if v.representation_id][0]
    assert rep.outcome is EligibilityOutcome.INDEXABLE           # 표현이 검색 경로다


def test_generated_representations_can_be_turned_off_by_rule():
    """*"지어낸 값을 색인하지 않는다"* 를 **구성으로** 고를 수 있어야 한다 —
    민감 코퍼스에서는 생성문을 아예 빼는 선택이 있다."""
    c = chunk("e5")
    elements = {"D1::e5": el("e5", desc="A circular emblem", src="vlm/m")}
    reps = DescriptionEnricher().enrich([c], elements, {})
    verdicts = RulesEligibility().judge([c], reps, {"allow_generated": False})
    assert not has_search_path(c.chunk_id, verdicts)


def test_every_chunk_gets_a_verdict():
    """🔴 판정이 빠진 것은 "적격" 도 "부적격" 도 아니라 **안 쟀다**는 뜻인데,
    하류가 그걸 조용히 적격으로 읽는다."""
    cs = [chunk("e1", raw="가"), chunk("e2"), chunk("e3", raw="다")]
    verdicts = RulesEligibility().judge(cs, [], {})
    judged = {v.chunk_id for v in verdicts if v.representation_id is None}
    assert judged == {c.chunk_id for c in cs}
