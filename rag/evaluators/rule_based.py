r"""규칙 기반 답변 채점기 — **수치 일치로 재고, 규약 둘을 집행한다** (C-17).

🔴 **왜 새로 만드나** — 채점 로직이 `runners/answer_score.py` 에 **함수로 박혀 있었다.**
러너에 박히면 교체·재사용·규약 변경이 안 되고, 실제로 `parts` 가 *"§11 평가 부품이 없다"* 를
**최전방 blocker** 로 띄우고 있었다. 그리고 그 채점기는 사람 판정과 **5건 중 0건 일치**였다.

## 집행하는 규약 둘 (2026-09-27 사용자 결정)

**P1 — 근거 있는 부재는 통과다.** 답이 문서에 없을 때 *"없다 + 왜 없는지"* 를 답하면 정답이다.
🔴 **지어내지 않은 것이 이 시스템의 핵심 가치**다. 없는 걸 없다고 말하는 것이 실패면
모델은 무엇이든 지어내는 쪽으로 밀린다.
▲ *"없다"* 만으로는 부족하다 — **이유**(기간 밖·모집단 다름 등)를 같이 말해야 통과다.

**P2 — 라벨 붙은 추가 값은 감점하지 않는다.** 물은 것 외의 값을 **정확한 라벨과 함께**
덧붙이는 것은 정보가 느는 것이지 오답이 아니다.
▲ 라벨이 틀렸거나(골드인데 실버 값) `judge_criteria` 가 오답으로 지목한 값이면 **실패**다.

## 안 고치는 것

`runners/answer_score.py` 는 **남긴다** — 기존 런이 그 판정으로 기록돼 있다.
새 경로가 이쪽이고, 둘을 비교하려면 같은 런에 둘 다 돌린다.
"""
from __future__ import annotations

import re
from typing import Any

from rag import registry
from rag.evaluators.base import AnswerVerdict

#: 값으로 세는 수. `1,700` · `62.9` · `-0.3`
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
#: 괄호 안은 **출처·조건 표기지 답이 아니다** — `"1,700단위 (2026-02호)"` 의 `2026`·`02`
PAREN = re.compile(r"\([^)]*\)")
#: 🔴 **단위가 붙은 수는 값이 아니다** (C-17 ②) — `1위`·`'24년`·`2026-02호` 의 `1`·`24`·`02`.
#: 전엔 이것들이 함정값 후보로 뽑혀 **맞은 답을 오답으로 셌다**
UNIT_SUFFIX = re.compile(r"(?<=\d)\s*(위|번째|년|년도|월|일|호|차|판|쪽|페이지|장)")
#: 🔴 **판본·날짜 표기는 값이 아니다** — `2026-02호`·`2026-07` 의 `2026`.
#: `UNIT_SUFFIX` 로는 못 잡는다(뒤가 `-` 라 단위가 아니다). **먼저 통째로 걷어낸다**
EDITION = re.compile(r"(?<!\d)(19|20)\d{2}-\d{1,2}(?!\d)")
#: 🔴 **인용 번호는 답이 아니다** (C-17 ②) — 생성이 다는 `[1]`·`[2]`
CITATION = re.compile(r"\[\s*\d+\s*\]")
#: 부재를 말하는 표현. **이유 없이 이것만 있으면 P1 통과가 아니다**
ABSENT = re.compile(r"없(다|음|습니다|어요)|담고 있지 않|포함되지 않|확인할 수 없|나와 있지 않")
#: 이유를 말하는 표현 — 기간·모집단·범위를 짚는다
REASON = re.compile(r"까지|이후|이전|범위|기간|대상|모집단|시점|해당(하지|되지)|수록|발행")


def _values(text: str, *, drop_paren: bool = False) -> list[str]:
    """**값으로 셀 수 있는 수**만 뽑는다. 표기는 통일한다(`1,700` == `1700`).

    빼는 것: 괄호 안(선택) · 인용 번호 · 단위가 붙은 수.
    """
    t = EDITION.sub(" ", CITATION.sub(" ", text or ""))
    if drop_paren:
        t = PAREN.sub(" ", t)
    t = UNIT_SUFFIX.sub("\x00", t)                 # 단위 표시를 자리표로 바꾼다
    out = []
    for m in NUM.finditer(t):
        if t[m.end():m.end() + 1] == "\x00":       # 바로 뒤가 단위면 값이 아니다
            continue
        out.append(m.group().replace(",", ""))
    return out


def trap_values(criteria: str, correct: list[str]) -> list[str]:
    """`judge_criteria` 가 **오답으로 지목한 값**. 관례가 아니면 아무것도 안 뽑는다.

    관례: *"88.62만명이면 통과. 213.39(실버)면 행 오선택"*
    🔴 **'통과' 뒤쪽만 본다** — 앞쪽에는 정답이 있다. 정답 숫자는 함정에서 뺀다.
    """
    if not criteria:
        return []
    m = re.search(r"(통과[.·,]?\s*)(.*)$", criteria, re.S)
    tail = m.group(2) if m else ""
    if not re.search(r"실패|오답|혼동|틀리|오선택", tail):
        return []
    return [v for v in _values(tail) if v not in set(correct)]


@registry.register("evaluator", "rule_numeric")
class RuleNumericEvaluator:
    """수치 일치 + P1 + P2."""

    evaluator_id = "rule_numeric"
    version = "1"

    @staticmethod
    def _anchor_values(case: Any) -> list[str]:
        """골든셋이 **구조로** 갖고 있는 정답 값 — `gold_evidence[].anchors[].values`.

        🔴 **왜 문자열만으로는 안 되나** `[09-27 실측]` — Q14 의 정답은
        `"3Q 누계 실적 2,181억 (477+667+1,037)"` 이고 괄호 안이 **출처가 아니라 계산식**이다.
        괄호를 출처로 보고 지우면 `477`·`667`·`1037` 이 정답에서 빠지고,
        `judge_criteria` 의 *"'3Q 1,037억'만 답하면 **부분** 실패"* 에서 `1037` 이
        **함정값으로 뽑혀 맞은 답이 오답이 된다.** 실제로 그렇게 찍혔다.
        ▲ 옛 채점기 주석이 이미 경고했다 — *"괄호 안에 진짜 답이 있는 문항이면 조용히 틀린다"*.
        """
        out: list[str] = []
        for ev in getattr(case, "gold_evidence", None) or []:
            for a in getattr(ev, "anchors", None) or []:
                out += [str(v).replace(",", "") for v in (getattr(a, "values", None) or [])]
        return out

    def score(self, case: Any, answer: str, *, abstained: bool) -> AnswerVerdict:
        ctype = str(getattr(case, "type", "") or "")
        expected = getattr(case, "expected_answer", "") or ""
        criteria = getattr(case, "judge_criteria", "") or ""
        answerable = bool(getattr(case, "answerable", True))
        cid = getattr(case, "case_id", "?")

        # ── P1 · 근거 있는 부재 ──────────────────────────────────────────
        # 🔴 **`type` 으로 가른다** — `expected_answer` 문자열 휴리스틱이 아니다.
        # Q06 이 그 실증이다: 정답이 *"문서에 없다 — '26년 7월까지만"* 이라
        # 숫자 `26`·`7` 이 들어 있어 **수치 채점이 그것을 정답 값으로 뽑는다**
        if ctype == "no_answer" or not answerable:
            said_absent = bool(ABSENT.search(answer)) or abstained
            said_reason = bool(REASON.search(answer))
            if said_absent and said_reason:
                return AnswerVerdict(cid, "abstain_correct", True, policy="P1",
                                     note="부재 + 이유를 말했다")
            if said_absent:
                return AnswerVerdict(cid, "partial", True, policy="P1",
                                     note="부재는 말했으나 **이유가 없다** — 왜 없는지까지 말해야 통과다")
            return AnswerVerdict(cid, "abstain_wrong", True, policy="P1",
                                 note="답이 없는 것이 정답인데 값을 냈다")

        want = _values(expected, drop_paren=True)
        # 🔴 **앵커 값은 정답이다** — 함정 후보에서 반드시 뺀다(위 docstring 참조)
        known_correct = list(dict.fromkeys(want + self._anchor_values(case)))
        if not want:
            # 🔴 **"못 잰다" 를 "틀렸다" 로 내보내지 않는다**
            # 🔴 **`wrong` 으로 내보내지 않는다** — 런 파일에 남으면 *"틀렸다"* 로 읽힌다
            return AnswerVerdict(cid, "not_scorable", False, policy="base",
                                 note="정답에 값이 없다 — 서술형. LLM judge 가 필요하다")
        if abstained:
            return AnswerVerdict(cid, "abstain_wrong", True, policy="base",
                                 note="답이 있는데 기권했다", missed=tuple(want))

        got = _values(answer)
        got_set = set(got)
        matched = [v for v in want if v in got_set]
        missed = [v for v in want if v not in got_set]
        traps = [t for t in trap_values(criteria, known_correct) if t in got_set]
        # P2 — 정답 외의 값. **세지만 감점하지 않는다**
        extra = [v for v in dict.fromkeys(got) if v not in set(known_correct)]

        if traps:
            return AnswerVerdict(cid, "wrong", True, policy="P2",
                                 matched=tuple(matched), missed=tuple(missed),
                                 traps=tuple(traps), extra=tuple(extra),
                                 note=f"함정값 {traps} — **라벨이 틀렸거나 근거 없는 값**이다")
        if not missed:
            note = (f"추가 값 {len(extra)}개는 **감점하지 않는다**(P2)" if extra else "")
            return AnswerVerdict(cid, "correct", True, policy="P2" if extra else "base",
                                 matched=tuple(matched), extra=tuple(extra), note=note)
        if matched:
            return AnswerVerdict(cid, "partial", True, policy="base",
                                 matched=tuple(matched), missed=tuple(missed),
                                 extra=tuple(extra), note=f"{len(matched)}/{len(want)} 일치")
        return AnswerVerdict(cid, "wrong", True, policy="base",
                             missed=tuple(missed), extra=tuple(extra))
