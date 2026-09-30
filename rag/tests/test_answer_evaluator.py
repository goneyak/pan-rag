r"""답변 채점기 — **C-17 세 결함과 규약 둘**을 못박는다.

🔴 옛 채점기는 사람 판정과 **5건 중 0건 일치**였다. 그 세 원인이 여기 전부 테스트로 있다.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from rag.evaluators import RuleNumericEvaluator
from rag.evaluators.rule_based import _values, trap_values


@dataclass
class Case:
    case_id: str = "Q"
    type: str = "table-lookup"
    answerable: bool = True
    expected_answer: str = ""
    judge_criteria: str = ""


E = RuleNumericEvaluator()


# ── P1 · 근거 있는 부재는 통과다 ────────────────────────────────────────
Q06 = Case("Q06", type="no_answer",
           expected_answer="문서에 없다 — 이 자료는 '26년 7월까지만 담는다")


def test_P1_부재와_이유를_말하면_정답이다():
    """🔴 **지어내지 않은 것이 핵심 가치다.** 옛 채점기는 이걸 `과잉기권` 으로 찍었다."""
    v = E.score(Q06, "문서에 없습니다. 이 자료는 '26년 7월까지만 담고 있습니다.", abstained=False)
    assert v.verdict == "abstain_correct" and v.policy == "P1"


def test_P1_이유_없이_없다고만_하면_부분이다():
    """*"없다"* 만으로는 부족하다 — **왜 없는지**를 말해야 통과다."""
    v = E.score(Q06, "해당 정보는 없습니다.", abstained=False)
    assert v.verdict == "partial" and "이유가 없다" in v.note


def test_P1_기권_표지만으로도_이유가_있으면_통과다():
    """생성이 `[근거없음]` 으로 기권해도 이유를 말했다면 정답이다."""
    v = E.score(Q06, "[근거없음] 자료 기간이 '26년 7월까지라 8월은 범위 밖입니다.", abstained=True)
    assert v.verdict == "abstain_correct"


def test_P1_은_정답_문자열의_숫자를_값으로_세지_않는다():
    """🔴 Q06 정답에 `26`·`7` 이 들어 있다 — `type` 으로 가르지 않으면 **그것을 답으로 센다**."""
    v = E.score(Q06, "8월 구독 비중은 44.2%입니다.", abstained=False)
    assert v.verdict == "abstain_wrong"          # 값을 냈으니 실패다


# ── P2 · 라벨 붙은 추가 값은 감점하지 않는다 ────────────────────────────
Q15 = Case("Q15", expected_answer="88.62만명",
           judge_criteria="88.62만명이면 통과. 213.39(실버)면 행 오선택")


def test_P2_추가_값을_병기해도_정답이다():
    """옛 채점기는 이걸 `▲부분` 으로 깎았다."""
    v = E.score(Q15, "골드는 88.62만명(비중 4.26%)입니다.", abstained=False)
    assert v.verdict == "correct" and "4.26" in v.extra and v.policy == "P2"


def test_P2_함정값을_섞으면_실패다():
    """추가 값이라고 다 봐주지 않는다 — `judge_criteria` 가 지목한 오답은 실패다."""
    v = E.score(Q15, "골드는 88.62만명, 실버는 213.39만명입니다.", abstained=False)
    assert v.verdict == "wrong" and "213.39" in v.traps


# ── C-17 ② · 값이 아닌 수를 값으로 세지 않는다 ──────────────────────────
@pytest.mark.parametrize("text,want", [
    ("1위 브랜드", []),                     # 순위
    ("'24년 실적", []),                     # 연도
    ("2026-02호 기준", []),                 # 발행 호
    ("[1] 근거에 따르면", []),               # 인용 번호
    ("88.62만명", ["88.62"]),               # 값 — 단위(만명)는 접미 목록에 없다
    ("1,700 억", ["1700"]),                 # 쉼표 표기 통일
])
def test_값이_아닌_수는_세지_않는다(text, want):
    assert _values(text) == want


def test_인용번호가_함정값으로_잡히지_않는다():
    """🔴 옛 채점기는 생성의 `[1]` 을 criterion 의 `1위`→`1` 과 맞춰 **함정 일치**로 셌다."""
    c = Case(expected_answer="42.9%", judge_criteria="42.9면 통과. 1위 브랜드 값을 쓰면 실패")
    v = E.score(c, "[1]에 따르면 42.9%입니다.", abstained=False)
    assert v.verdict == "correct" and not v.traps


def test_criteria_관례가_아니면_함정을_안_뽑는다():
    """잘못 뽑으면 **정답을 오답으로 센다.** 관례가 아니면 빈 목록이다."""
    assert trap_values("그냥 설명 문장이다", ["1"]) == []


# ── 못 재는 것을 틀린 것으로 내보내지 않는다 ────────────────────────────
def test_서술형은_scorable_이_아니다():
    """🔴 분모 0 에서 비율을 만들지 않는다 — *"안 쟀다"* 와 *"틀렸다"* 는 다르다."""
    v = E.score(Case(expected_answer="상승 추세다"), "상승했습니다.", abstained=False)
    assert v.scorable is False and v.verdict == "not_scorable" and "judge" in v.note


def test_답이_있는데_기권하면_실패다():
    v = E.score(Q15, "[근거없음]", abstained=True)
    assert v.verdict == "abstain_wrong" and "88.62" in v.missed


# ── 앵커 값을 함정으로 치지 않는다 (2026-09-27 실런이 잡았다) ──────────────
class _A:
    def __init__(self, values): self.values = values
class _Ev:
    def __init__(self, anchors): self.anchors = anchors


@dataclass
class CaseA(Case):
    gold_evidence: tuple = ()


def test_앵커_값은_함정이_아니다():
    """🔴 Q14 실사례 — 정답 괄호가 **출처가 아니라 계산식**이라 문자열 추출이 놓쳤다.

    `judge_criteria` 의 *"'3Q 1,037억'만 답하면 **부분** 실패"* 에서 `1037` 이 함정으로 뽑혀
    **맞은 답이 오답**으로 찍혔다. 골든셋이 앵커로 갖고 있는 값을 쓰면 안 걸린다.
    """
    c = CaseA("Q14", type="multi-evidence",
              expected_answer="연간 목표 2,000억 · 3Q 누계 실적 2,181억 (477+667+1,037)",
              judge_criteria=("목표 2,000억과 분기 실적을 둘 다 대면 통과. "
                              "표만 보고 '3Q 1,037억'만 답하면 부분 실패. "
                              "▲ 3,500억과 혼동하면 실패"),
              gold_evidence=(_Ev([_A(["477", "667", "1,037"])]),))
    v = E.score(c, "목표 2,000억 대비 3Q 누계 2,181억(477+667+1,037)입니다.", abstained=False)
    assert v.verdict == "correct" and "1037" not in v.traps


def test_앵커에_없는_혼동값은_여전히_함정이다():
    """규칙이 느슨해진 게 아니다 — `3500` 은 앵커에 없으므로 그대로 걸린다."""
    c = CaseA("Q14", type="multi-evidence",
              expected_answer="연간 목표 2,000억 · 3Q 누계 실적 2,181억",
              judge_criteria="둘 다 대면 통과. ▲ 3,500억과 혼동하면 실패",
              gold_evidence=(_Ev([_A(["477", "667", "1,037"])]),))
    v = E.score(c, "목표 3,500억 대비 2,181억입니다.", abstained=False)
    assert v.verdict == "wrong" and "3500" in v.traps
