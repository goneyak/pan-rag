"""골든셋 계약 테스트 — 불변식이 **실제로 거르는지** 잰다.

값은 상상하지 않았다. 전부 `corpus/{dev,test}-v3.jsonl` 실물이다 (v5 로그):
  · Q37 — 2026-02 p.11 주요 지표 1,700단위 (span + anchor 를 둘 다 가진 문항)
  · V05 — span p.8 text / anchor p.11 table. **한 문항에 눌려 있던 근거 둘**
  · V41 — `'유동성 제약 완화효과'` 9자. 코퍼스 policy 의 짧은 span 경계
  · V15 — type=no_answer 인데 answerable=True. catalog 가 검사하지 **않는** 자리

두 가지를 잰다:
  (1) 실물이 통과하나 — 계약이 현실을 담을 수 있나
  (2) **깨진 입력이 막히나** — 불변식이 장식이 아닌가

`60문항이 통과한다` 는 (1) 뿐이다. 이 파일이 없으면 (2) 를 아무도 안 잰다.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from rag.evaluation import CorpusCatalog, EvidencePolicy, Severity, validate_cases
from rag.schema.case import (CaseSplit, CaseStatus, GoldAnchor, GoldEvidence,
                             GoldenCase, MatchMode, SourceLocator, VerificationRecord)

# ── 실물 값 ──────────────────────────────────────────────────────────────
Q37_SPAN = "올해 주요 지표는 직전 계획을 크게 웃도는 1,700단위로 예상된다"
V41_SHORT_SPAN = "일시적 제약 완화효과"         # 공백 뺀 9자 — policy 문턱 12자 아래
VERIFIED = VerificationRecord(against_original=True, verified_by="reviewer-a",
                              verified_at=datetime(2026, 9, 8))


def span_ev(eid: str = "EV-01", text: str = Q37_SPAN, modality: str = "text") -> GoldEvidence:
    return GoldEvidence(evidence_id=eid, source_document_id="2026-02", edition="2026-02",
                        locator=SourceLocator(page_start=11, page_end=11),
                        modality=modality, evidence_text=text, match_policy=MatchMode.SPAN)


def anchor_ev(eid: str = "EV-02", row_unique: bool | None = True) -> GoldEvidence:
    return GoldEvidence(
        evidence_id=eid, source_document_id="2026-02", edition="2026-02",
        locator=SourceLocator(page_start=11, page_end=11), modality="table",
        anchors=[GoldAnchor(label="주요 지표", values=["1,700"], row_unique=row_unique, n_units=2)],
        match_policy=MatchMode.ANCHOR)


def case(**kw) -> GoldenCase:
    base = dict(case_id="Q37", query="26년 2월에 낸 전망에서 그 해 경상수지 흑자를 얼마로 봤어?",
                type="fact", answerable=True, split=CaseSplit.DEV, status=CaseStatus.REVIEWED,
                gold_evidence=[span_ev()])
    base.update(kw)
    return GoldenCase(**base)


# ══ (1) 실물이 통과하나 ═══════════════════════════════════════════════════

def test_실물_문항이_통과한다():
    c = case(status=CaseStatus.APPROVED, verification=VERIFIED,
             gold_evidence=[span_ev(), anchor_ev()],
             expected_answer="1,700단위 (2026-02호 · 2026년 전망)",
             intent="요약표와 본문 어느 쪽을 회수해도 같은 값이 나오는가",
             diagnostic_tags=["difficulty:easy"])
    assert len(c.gold_evidence) == 2
    assert c.expected_answer is not None      # generation 평가가 쓸 자리가 살아 있다
    assert c.intent is not None


def test_V05처럼_근거가_둘이면_따로_담긴다():
    """span p.8 text 와 anchor p.11 table 은 **서로 다른 근거**다. 한 evidence 에 합치지 않는다."""
    text_ev = GoldEvidence(evidence_id="EV-01", source_document_id="2025-08", edition="2025-08",
                           locator=SourceLocator(page_start=8, page_end=8), modality="text",
                           evidence_text="주요 지표는 25년 1,100단위, 26년 850단위",
                           match_policy=MatchMode.SPAN)
    table_ev = GoldEvidence(evidence_id="EV-02", source_document_id="2025-08", edition="2025-08",
                            locator=SourceLocator(page_start=11, page_end=11), modality="table",
                            anchors=[GoldAnchor(label="주요 지표", values=["1,100", "850", "990"],
                                                row_unique=True, n_units=1)],
                            match_policy=MatchMode.ANCHOR)
    c = case(case_id="V05", gold_evidence=[text_ev, table_ev])
    assert {e.modality for e in c.gold_evidence} == {"text", "table"}
    assert {e.locator.page_start for e in c.gold_evidence} == {8, 11}


def test_answerable_False_는_근거가_없어야_한다():
    c = case(case_id="V16", answerable=False, gold_evidence=[])
    assert c.gold_evidence == []


# ══ (2) 깨진 입력이 막히나 ════════════════════════════════════════════════

def test_locator_가_비면_막힌다():
    # 원문 어디인지 모르는 근거는 근거가 아니다
    with pytest.raises(ValidationError, match="최소 하나가 필요하다"):
        SourceLocator()


def test_page_역전이_막힌다():
    with pytest.raises(ValidationError, match="page_start"):
        SourceLocator(page_start=11, page_end=8)


def test_modality_가_비면_막힌다():
    # gold modality 가 없으면 "검색이 표를 올렸다" 같은 진단이 성립하지 않는다
    with pytest.raises(ValidationError, match="modality"):
        GoldEvidence(evidence_id="EV-01", source_document_id="2026-02",
                     locator=SourceLocator(page_start=11), modality="   ",
                     evidence_text=Q37_SPAN, match_policy=MatchMode.SPAN)


@pytest.mark.parametrize("policy,text,anchors", [
    (MatchMode.SPAN, None, [GoldAnchor(label="주요 지표", values=["1,700"])]),   # span 인데 text 없음
    (MatchMode.ANCHOR, Q37_SPAN, []),                                          # anchor 인데 anchors 없음
    (MatchMode.SPAN_AND_ANCHOR, Q37_SPAN, []),                                 # 둘 다 필요한데 하나뿐
    (MatchMode.SPAN_AND_ANCHOR, None, [GoldAnchor(label="주요 지표", values=["1,700"])]),
    (MatchMode.SPAN_OR_ANCHOR, None, []),                                      # 둘 다 없음
])
def test_판정방식에_재료가_없으면_막힌다(policy, text, anchors):
    """재료 없는 evidence 는 영원히 FAIL 로 채점된다 —
    그건 '못 찾았다' 가 아니라 '잴 수 없다' 이고, 둘이 섞이면 진단이 무의미해진다."""
    with pytest.raises(ValidationError, match="match_policy"):
        GoldEvidence(evidence_id="EV-01", source_document_id="2026-02",
                     locator=SourceLocator(page_start=11), modality="text",
                     evidence_text=text, anchors=anchors, match_policy=policy)


def test_evidence_id_중복이_막힌다():
    # 겹치면 paired 비교가 틀린 짝을 만든다. 조용히 틀린다
    with pytest.raises(ValidationError, match="evidence_id 중복"):
        case(gold_evidence=[span_ev("EV-01"), anchor_ev("EV-01")])


def test_답이_없는데_근거를_들면_막힌다():
    with pytest.raises(ValidationError, match="answerable=False"):
        case(answerable=False, gold_evidence=[span_ev()])


@pytest.mark.parametrize("verification", [
    None,                                                                    # 기록 자체가 없다
    VerificationRecord(against_original=False, verified_by="reviewer-a"),        # 원본 대조가 아니다
    VerificationRecord(against_original=True, verified_by=None),             # 누가 했는지 없다 — 실물이 여기 걸렸다
    VerificationRecord(against_original=True, verified_by="  "),
])
def test_approved_는_원본대조_기록을_요구한다(verification):
    """`status` 는 annotation maturity 이지 evidence provenance 가 아니다.

    `[실측]` 실물 60문항 중 `verified` 35건이 있었지만 대조 기록은 20건뿐이었고,
    그 20건조차 `verified_by` 가 없어 전부 여기서 걸렸다."""
    with pytest.raises(ValidationError, match="원본 대조 기록"):
        case(status=CaseStatus.APPROVED, verification=verification)


def test_approved_인데_근거가_없으면_막힌다():
    with pytest.raises(ValidationError, match="gold_evidence 가 없다"):
        case(status=CaseStatus.APPROVED, verification=VERIFIED, gold_evidence=[])


def test_reviewed_는_같은_문턱에_안_걸린다():
    """draft/reviewed 는 채워지는 중이다. 여기까지 막으면 미완성 문항을 파일에 둘 수조차 없다."""
    c = case(status=CaseStatus.REVIEWED, verification=None, gold_evidence=[])
    assert c.status is CaseStatus.REVIEWED


def test_오타_필드가_막힌다():
    # extra="forbid" — 설정을 바꿨는데 결과가 안 변하는 가장 비싼 디버깅을 막는다
    with pytest.raises(ValidationError):
        case(answerble=True)      # answerable 오타


# ══ (3) 코퍼스 정의가 실제로 거르나 ═══════════════════════════════════════

@pytest.fixture
def catalog(tmp_path):
    p = tmp_path / "type_catalog.yaml"
    p.write_text(
        "corpus: t\n"
        "types:\n"
        "  fact:\n    expected_answerable: true\n"
        "  no_answer:\n    desc: 비워둔다 — 검사하지 않는다\n"
        "modalities:\n  text: 본문\n  table: 표\n"
        "diagnostic_tag_prefixes:\n  difficulty: [easy, medium, hard]\n", encoding="utf-8")
    return CorpusCatalog.load(p)


@pytest.fixture
def policy(tmp_path):
    p = tmp_path / "evidence_policy.yaml"
    p.write_text(
        "corpus: t\n"
        "span:\n  min_chars: 12\n  require_unique_within_corpus: false\n"
        "anchor:\n  require_row_unique: true\n"
        "overrides: []\n", encoding="utf-8")
    return EvidencePolicy.load(p)


def codes(vios, severity=None):
    return {v.code for v in vios if severity is None or v.severity is severity}


def test_등록되지_않은_어휘가_ERROR_로_잡힌다(catalog, policy):
    vios = validate_cases([case(type="clause_reference")], catalog, policy)
    assert "unknown_type" in codes(vios, Severity.ERROR)

    vios = validate_cases([case(gold_evidence=[span_ev(modality="figure")])], catalog, policy)
    assert "unknown_modality" in codes(vios, Severity.ERROR)


def test_expected_answerable_이_있으면_대조한다(catalog, policy):
    vios = validate_cases([case(type="fact", answerable=False, gold_evidence=[])], catalog, policy)
    assert "answerable_conflict" in codes(vios, Severity.ERROR)


def test_expected_answerable_이_없으면_검사하지_않는다(catalog, policy):
    """`[실측]` V15 — type=no_answer 인데 answerable=True 다. 모순이 아니라
    '없음을 입증할 근거가 문서에 있는' 문항이다. catalog 가 값을 안 적었으므로 통과해야 한다."""
    vios = validate_cases([case(case_id="V15", type="no_answer", answerable=True)], catalog, policy)
    assert "answerable_conflict" not in codes(vios)


def test_짧은_span_이_WARN_으로_잡힌다(catalog, policy):
    c = case(case_id="V41", gold_evidence=[span_ev(text=V41_SHORT_SPAN)])
    vios = validate_cases([c], catalog, policy)
    assert "short_span" in codes(vios, Severity.WARN)
    assert "short_span" not in codes(vios, Severity.ERROR)   # 문항은 유효하다. 위험만 기록한다


def test_근거를_적은_예외는_통과시킨다(tmp_path, catalog):
    p = tmp_path / "p.yaml"
    p.write_text("corpus: t\nspan:\n  min_chars: 12\nanchor:\n  require_row_unique: true\n"
                 "overrides:\n  - case_id: V41\n    evidence_id: EV-01\n"
                 "    allow_short_span: true\n    reason: 표의 고유 행 레이블\n", encoding="utf-8")
    c = case(case_id="V41", gold_evidence=[span_ev(text=V41_SHORT_SPAN)])
    assert "short_span" not in codes(validate_cases([c], catalog, EvidencePolicy.load(p)))


def test_row_unique_가_아닌_anchor_가_WARN_이다(catalog, policy):
    c = case(gold_evidence=[anchor_ev(row_unique=False)])
    assert "anchor_not_row_unique" in codes(validate_cases([c], catalog, policy), Severity.WARN)


def test_등록되지_않은_태그(catalog, policy):
    vios = validate_cases([case(diagnostic_tags=["difficulty:trivial"])], catalog, policy)
    assert "unknown_tag_value" in codes(vios, Severity.ERROR)
    vios = validate_cases([case(diagnostic_tags=["lane:table"])], catalog, policy)
    assert "unknown_tag_prefix" in codes(vios, Severity.WARN)


def test_구현없는_검사를_켜두면_조용히_통과하지_않는다(tmp_path, catalog):
    """policy 가 요구하는데 구현이 없으면 **안 쟀다는 사실**이 위반으로 올라와야 한다.
    '검사했는데 통과' 와 '안 쟀다' 를 섞으면 다음 사람이 전자로 읽는다."""
    p = tmp_path / "p.yaml"
    p.write_text("corpus: t\nspan:\n  min_chars: 12\n  require_unique_within_corpus: true\n"
                 "anchor: {}\noverrides: []\n", encoding="utf-8")
    vios = validate_cases([case()], catalog, EvidencePolicy.load(p))
    assert "unique_check_not_implemented" in codes(vios)


def test_정상_문항은_위반이_없다(catalog, policy):
    c = case(status=CaseStatus.APPROVED, verification=VERIFIED,
             gold_evidence=[span_ev(), anchor_ev()], diagnostic_tags=["difficulty:easy"])
    assert validate_cases([c], catalog, policy) == []
