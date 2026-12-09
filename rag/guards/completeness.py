"""F5 — **물은 만큼 답했나.** 정답을 모르는 채로 잰다.

🔴 **왜 필요한가 — `[실측 2026-09-15]`.** 프롬프트 규칙 5가 *"질문이 여러 항목·시점을
물으면 전부 답한다"* 인데 **아무도 검사하지 않았다.** Q40(경상수지 궤적 4개)은 답이
뒤엉켰고 Q39 는 일부만 말했는데, 둘 다 *"검색이 못 찾아서"* 로 읽혔다.

**`All@k` 는 검색만 잰다.** 근거 4개를 다 물어왔는지는 보지만, **답이 그중 몇 개를 썼는지는
아무도 안 본다.** judge 는 pass/fail 이진이라 "셋은 맞고 하나를 빠뜨렸다" 를 표현하지 못한다.

## 이 관문의 진짜 값어치 — **책임을 가른다**

    요구한 축 값        질의가 "25.8월부터 26.5월까지" 라고 말한 판본 4개
      ├ 근거에 없다  →  🔴 **검색 탓.** 생성기는 답할 수 없었다
      └ 근거에 있다  →  답했나?
            ├ 답했다     ✅
            └ 안 했다  →  🔴 **생성 탓.** 근거를 받고도 빠뜨렸다

이 구분이 없으면 다근거 문항의 실패가 전부 "검색 탓" 으로 뭉뚱그려진다.

## 어떻게 귀속하나 — **고유 숫자만 쓴다**

같은 값이 여러 판본에 있으면 답의 그 숫자가 **어느 판본에서 왔는지 알 수 없다.**
(`[실측]` V37 브렌트유: `63 → 63 → 64 → 93` — 앞 두 호가 같은 값이다.)
그래서 **그 축 값의 근거에만 있고 다른 축엔 없는 숫자**로만 귀속하고,
고유 숫자가 없는 축은 **판정하지 않고 `ambiguous` 로 센다.**

▲ 이것도 D-028 을 지킨다 — 숫자를 부분 문자열로 찾지 않는다.
"""
from __future__ import annotations

from rag.guards.base import Finding, GuardResult, Verdict
from rag.guards.citation import SRC_HEAD, _verifiable
from rag.guards.grounding import _expand, _nums


def check_completeness(answer: str, contexts: list[tuple[str, str, str | None]],
                       required: list[str], *, axis: str = "edition",
                       query: str = "") -> GuardResult:
    """`contexts` 는 `(chunk_id, 본문, 축값)`. `required` 는 질의가 요구한 축 값 목록.

    `required` 가 2개 미만이면 **검사하지 않는다** — 항목이 하나인 질문에
    "완전성" 은 무의미하고, 억지로 재면 그 숫자가 곧 거짓이 된다.
    """
    r = GuardResult(guard="completeness",
                    checked=[f"axis={axis}", "required_values_answered"],
                    not_checked=[
                        "🔴 **귀속이 애매한 축은 판정하지 않는다** — 답이 쓴 값이 여러 축 근거에 "
                        "다 있으면 어디서 왔는지 알 수 없다 (`ambiguous`). 전제표처럼 한 근거가 "
                        "두 판본 값을 같이 담으면 여기로 빠진다",
                        "서술로 퉁친 답 — `네 호 연속 상향` 처럼 값을 안 쓰면 빠뜨린 것으로 잡힌다. "
                        "질문이 궤적을 물었으면 값을 말해야 한다는 판단이 깔려 있다",
                        "축이 **하나**일 때만 본다 — 질의가 두 축을 걸면(판본 × 지표) 못 잰다",
                        "요구 축 값 자체가 틀렸을 가능성 — `FilterResolver` 가 잘못 뽑으면 "
                        "이 관문도 같이 틀린다",
                    ])
    if len(required) < 2:
        # 🔴 **0 과 1 을 뭉개지 않는다** `[실측 2026-09-17]`.
        # `required` 가 **비는** 것은 "질의가 항목을 하나만 물었다" 가 아니라
        # 대개 **축 이름이 안 맞아 resolver 가 하나도 못 뽑았다**는 뜻이다
        # (`pipeline/runner.py` 가 `f.axis == "edition"` 을 박아 두고 있다 — 축이 `model` 인
        # 코퍼스에서는 항상 빈다). 한 사유로 적으면 **축 결합이 "무의미한 질의" 로 위장된다.**
        why = ("🔴 요구 축 값이 **하나도 없다** — 질의가 단일 항목이거나, "
               f"resolver 가 축 '{axis}' 를 못 뽑았다(축 이름 불일치). **둘을 구분하려면 "
               "resolver 설정을 본다**" if not required
               else "요구 항목이 1개 — 완전성이 무의미하다")
        r.stats = {"axis": axis, "required": len(required), "skipped": True,
                   "skip_reason": "no_required_values" if not required else "single_value",
                   "why": why}
        return r

    # 축 값별 근거 숫자
    by_axis: dict[str, set[str]] = {v: set() for v in required}
    for _cid, text, av in contexts:
        if av in by_axis:
            by_axis[av] |= set(_nums(text))

    a_nums, _ = _verifiable(_nums(SRC_HEAD.sub(" ", answer or "")), set(_nums(query)))
    a_set = _expand(set(a_nums))

    in_ctx, answered, ambiguous, missing_ctx, dropped = [], [], [], [], []
    for v in required:
        mine = by_axis[v]
        if not mine:
            missing_ctx.append(v)                      # 🔴 검색이 이 축을 못 가져왔다
            continue
        in_ctx.append(v)
        others = set().union(*(by_axis[o] for o in required if o != v)) if len(required) > 1 else set()
        # 🔴 **세 갈래다. 두 갈래로 나누면 오탐이 난다** (`[실측]` V40).
        #
        #   ① 이 축 근거의 숫자를 **하나도 안 썼다**      → 확실히 빠뜨렸다
        #   ② 썼지만 그 값이 **다른 축에도 있다**          → 귀속 불가. 판정하지 않는다
        #   ③ 이 축에만 있는 값을 썼다                     → 확실히 답했다
        #
        # V40("26.5월호가 직전 호보다 올렸나")은 답이 `2.8` 과 `2.5` 를 **다 말했는데**
        # 전제표가 `2.5 → 2.8 [+0.3]` 처럼 **두 판본 값을 한 근거에 담고 있어서**
        # 고유 숫자가 아니었다. 고유값만 보면 완전한 답이 "빠뜨림" 으로 잡힌다 —
        # **고유 숫자를 쓴 것은 참조의 충분조건이지 필요조건이 아니다.**
        uniq = mine - others
        if not (a_set & _expand(mine)):
            dropped.append(v)                          # ① 근거를 받고도 안 썼다
        elif not (uniq and (a_set & _expand(uniq))):
            ambiguous.append(v)                        # ② 귀속 불가
        else:
            answered.append(v)                         # ③

    if missing_ctx:
        r.findings.append(Finding(
            rule="axis_missing_from_context", verdict=Verdict.WARN, where="answer",
            detail=f"질의가 요구한 {axis} {missing_ctx} 의 근거가 **전달 컨텍스트에 없다** — 검색 또는 컨텍스트 구성 단계 확인"))
    if dropped:
        r.findings.append(Finding(
            rule="incomplete_answer", verdict=Verdict.WARN, where="answer",
            detail=f"{axis} {dropped} 는 **근거가 있었는데 답이 안 썼다** — 생성 쪽이다"))

    judged = len(answered) + len(dropped)
    r.stats = {
        "axis": axis, "required": len(required),
        "in_context": len(in_ctx), "answered": len(answered),
        # 🔴 **두 실패를 갈라 센다** — 이 관문의 존재 이유다
        "missing_from_context": len(missing_ctx),      # 검색 탓
        "dropped_by_generator": len(dropped),          # 생성 탓
        "ambiguous": len(ambiguous),                   # 판정 불가
        "completeness": round(len(answered) / judged, 4) if judged else None,
        "values": {"answered": answered, "dropped": dropped,
                   "missing": missing_ctx, "ambiguous": ambiguous},
    }
    if r.findings:
        r.verdict = Verdict.WARN
    return r
