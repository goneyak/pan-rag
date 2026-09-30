"""P0-1 Phase 1 — 색인 입력의 단일 진입점 (`IndexCandidate`).

🔴 **무엇을 고정하나** — *"색인에 무엇이 들어갈 수 있는가"* 의 문을 하나로 만든 것.
앞 판은 `DescriptionEnricher`·`RulesEligibility` 가 **있는데 색인 경로가 안 불렀다**
(호출부가 정의·테스트·`loss.py` 뿐이었다 · 실측 2026-09-28). README 는 그걸 *"풀렸다"* 고
적고 있었다 — 거짓 계약이었다 (P-060).

▲ **수치 동일을 배선의 증거로 읽지 않는다** — 이 코퍼스는 figure 가 전부 본문을 가져서
전후가 같게 나오는 게 정상이다. 여기서 재는 것은 **계약과 회계**다.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag.representations.candidates import (CandidateContractError,
                                           assert_conservation,
                                           build_candidates)
from rag.schema.index_candidate import (BackendOutcome, BackendPlanDecision,
                                        IndexCandidate, candidate_id_for,
                                        content_sha256)
from rag.schema.representation import (ChunkEligibility, ChunkRepresentation,
                                       EligibilityOutcome, RepresentationKind)


def _rep(rid: str, text: str = "본문", *, kind=RepresentationKind.RAW,
         generated: bool = False, version: str = "1") -> ChunkRepresentation:
    return ChunkRepresentation(
        chunk_id="c1", representation_id=rid, kind=kind, text=text,
        generated=generated, generated_by="vlm/x" if generated else None,
        source_element_ids=["e1"], enricher_id="t", enricher_version=version)


def _verdict(rid: str, outcome: EligibilityOutcome) -> ChunkEligibility:
    return ChunkEligibility(chunk_id="c1", representation_id=rid, outcome=outcome,
                            reason="테스트", eligibility_id="rules", eligibility_version="1")


# ── fail-closed ──────────────────────────────────────────────────────────
def test_representation_without_verdict_cannot_be_indexed():
    """🔴 **판정을 빠뜨린 것을 "적격" 으로 읽지 않는다.** 이걸 허용하면 P0-1 이 아무것도 막지 못한다."""
    with pytest.raises(CandidateContractError, match="적격성 판정이 없다"):
        build_candidates([_rep("c1::rep::raw")], [])


def test_duplicate_verdict_is_refused():
    """판정이 둘이면 **어느 것이 정본인지** 정해야 한다 — 조용히 하나를 고르지 않는다."""
    rid = "c1::rep::raw"
    with pytest.raises(CandidateContractError, match="판정이 둘이다"):
        build_candidates([_rep(rid)], [_verdict(rid, EligibilityOutcome.INDEXABLE),
                                       _verdict(rid, EligibilityOutcome.EXCLUDED_BY_RULE)])


@pytest.mark.parametrize("outcome", [EligibilityOutcome.EXCLUDED_BY_RULE,
                                     EligibilityOutcome.NO_SEARCH_PATH,
                                     EligibilityOutcome.ERROR])
def test_non_indexable_produces_no_candidate(outcome):
    """🔴 `INDEXABLE` 이 아닌 것은 **candidate 가 아예 생기지 않는다.**

    `eligible: bool` 을 두고 러너가 확인하는 구조와 다르다 — **존재 자체가 허용 표시**다.
    """
    rid = "c1::rep::raw"
    cands, counts = build_candidates([_rep(rid)], [_verdict(rid, outcome)])
    assert cands == []
    assert counts[outcome.value] == 1 and counts["candidates"] == 0


def test_indexable_produces_exactly_one_candidate():
    rid = "c1::rep::raw"
    cands, counts = build_candidates([_rep(rid)], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    assert len(cands) == 1 and counts["candidates"] == 1
    c = cands[0]
    assert c.eligibility_id == "rules" and c.eligibility_version == "1"


def test_candidate_carries_proof_of_judgement():
    """🔴 *"판정을 거쳤다"* 를 **candidate 자신이** 증명한다 — 런타임 검사로만 지키면 그건 감사다."""
    rid = "c1::rep::raw"
    cands, _ = build_candidates([_rep(rid)], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    assert "eligible" not in cands[0].model_dump(), "허용 여부를 필드로 두지 않는다"
    assert cands[0].eligibility_id and cands[0].eligibility_version


# ── 회계 ─────────────────────────────────────────────────────────────────
def test_conservation_holds_across_outcomes():
    """`representations = indexable + excluded + no_search_path + error` (설계 §13)."""
    reps, verds, plan = [], [], [
        ("a", EligibilityOutcome.INDEXABLE), ("b", EligibilityOutcome.EXCLUDED_BY_RULE),
        ("c", EligibilityOutcome.NO_SEARCH_PATH), ("d", EligibilityOutcome.ERROR),
        ("e", EligibilityOutcome.INDEXABLE)]
    for name, outcome in plan:
        rid = f"c1::rep::{name}"
        reps.append(_rep(rid)); verds.append(_verdict(rid, outcome))
    cands, counts = build_candidates(reps, verds)
    assert counts["representations"] == 5
    assert counts["candidates"] == len(cands) == 2
    assert sum(counts[o.value] for o in EligibilityOutcome) == 5


def test_assert_conservation_catches_missing_judgement():
    """🔴 회계가 깨지면 **멈춘다.** 분모가 조용히 줄어드는 상태를 없애는 게 P0-1 의 실질이다."""
    bad = {"representations": 10, "candidates": 3,
           EligibilityOutcome.INDEXABLE.value: 3,
           EligibilityOutcome.EXCLUDED_BY_RULE.value: 1,
           EligibilityOutcome.NO_SEARCH_PATH.value: 0,
           EligibilityOutcome.ERROR.value: 0}
    with pytest.raises(CandidateContractError, match="판정 합"):
        assert_conservation(bad)


def test_assert_conservation_catches_indexable_candidate_mismatch():
    bad = {"representations": 4, "candidates": 1,
           EligibilityOutcome.INDEXABLE.value: 3,
           EligibilityOutcome.EXCLUDED_BY_RULE.value: 1,
           EligibilityOutcome.NO_SEARCH_PATH.value: 0,
           EligibilityOutcome.ERROR.value: 0}
    with pytest.raises(CandidateContractError, match="1:1"):
        assert_conservation(bad)


# ── 결정성 ───────────────────────────────────────────────────────────────
def test_candidate_id_is_deterministic():
    rid = "c1::rep::raw"
    a, _ = build_candidates([_rep(rid)], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    b, _ = build_candidates([_rep(rid)], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    assert a[0].candidate_id == b[0].candidate_id


def test_candidate_id_changes_when_content_or_version_changes():
    """내용이나 표현 판이 바뀌면 **다른 candidate** 다 — 재임베딩 대상을 가리려면 이게 필요하다."""
    rid = "c1::rep::raw"
    base, _ = build_candidates([_rep(rid, "본문")], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    other, _ = build_candidates([_rep(rid, "다른 본문")], [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    bumped, _ = build_candidates([_rep(rid, "본문", version="2")],
                                 [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    ids = {base[0].candidate_id, other[0].candidate_id, bumped[0].candidate_id}
    assert len(ids) == 3


def test_candidate_id_has_no_model_axis():
    """🔴 **모델 축을 넣지 않는다** — 넣으면 *"표현이 바뀌었나"* 와 *"모델이 바뀌었나"* 가
    한 수에 뭉개진다. 임베딩 identity 는 `cache_key`·`input_hash`·`model_digest` 가 갖는다.
    """
    h = content_sha256("본문")
    assert candidate_id_for("c1", "r", "1", h) == candidate_id_for("c1", "r", "1", h)


# ── 스키마 불변식 ────────────────────────────────────────────────────────
def test_empty_content_cannot_become_candidate():
    with pytest.raises(ValidationError):
        IndexCandidate(candidate_id="x", chunk_id="c1", representation_id="r",
                       representation_kind="raw", content="", source_kind="source",
                       source_element_ids=["e1"], representation_version="1",
                       content_sha256=content_sha256(""), eligibility_id="r",
                       eligibility_version="1")


def test_generated_candidate_must_point_at_source_elements():
    """생성문이 원본을 못 가리키면 *"검색은 됐는데 문서 어디인지 못 댄다"* 가 된다."""
    h = content_sha256("설명")
    with pytest.raises(ValidationError):
        IndexCandidate(candidate_id="x", chunk_id="c1", representation_id="r",
                       representation_kind="description", content="설명",
                       source_kind="generated", source_element_ids=[],
                       representation_version="1", content_sha256=h,
                       eligibility_id="r", eligibility_version="1")


def test_source_kind_is_derived_from_generated_flag():
    """`generated` 에서 **파생시킨다** — 손으로 다시 정하면 두 값이 갈린다."""
    rid = "c1::rep::description"
    cands, _ = build_candidates(
        [_rep(rid, "설명", kind=RepresentationKind.DESCRIPTION, generated=True)],
        [_verdict(rid, EligibilityOutcome.INDEXABLE)])
    assert cands[0].source_kind == "generated"


def test_content_hash_must_match_content():
    """내용을 고치고 해시를 안 고치면 **거부한다** — 캐시·retire 판정이 그 해시에 걸린다."""
    with pytest.raises(ValidationError):
        IndexCandidate(candidate_id="x", chunk_id="c1", representation_id="r",
                       representation_kind="raw", content="본문", source_kind="source",
                       source_element_ids=["e1"], representation_version="1",
                       content_sha256=content_sha256("다른 것"),
                       eligibility_id="r", eligibility_version="1")


# ── backend 는 다른 층이다 ───────────────────────────────────────────────
def test_backend_decision_is_a_separate_layer():
    """🔴 **적격성과 backend 수용은 다른 질문이다.**

    3,272자 표가 그 차이다 — **검색 가치는 있고**(`INDEXABLE`) 한도는 **넘는다**.
    이걸 eligibility 의 EXCLUDE 로 만들면 의미가 망가진다 (설계 §12).
    """
    d = BackendPlanDecision(candidate_id="cand:x", outcome=BackendOutcome.REJECTED_BY_BACKEND,
                            reason="chars>2048", backend_id="memory_dense",
                            detail={"chars": 3272})
    assert d.outcome is BackendOutcome.REJECTED_BY_BACKEND
    # 적격성 값과 **겹치지 않는다** — 두 축을 한 enum 으로 합치지 않았다
    assert {o.value for o in BackendOutcome}.isdisjoint(
        {o.value for o in EligibilityOutcome} - {"error"})


def test_backend_reason_is_required():
    with pytest.raises(ValidationError):
        BackendPlanDecision(candidate_id="cand:x", outcome=BackendOutcome.ACCEPTED,
                            reason="", backend_id="memory_dense")
