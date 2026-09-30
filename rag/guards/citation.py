"""F3-b — **인용 하나하나가 맞나.** `grounding` 의 인용 검사보다 촘촘하다.

🔴 **왜 따로 두나 — `grounding` 의 인용 검사는 느슨하다.**

`check_grounding` 의 `citation_mismatch` 는 *"답의 숫자 집합"* 과 *"인용된 근거 **전체**의
숫자 집합"* 이 **하나라도 겹치면 통과**시킨다. 그래서 이런 답이 통과한다:

    "증가율은 1.6% [1], 잔액은 1,700단위 [2] 다"
     └ 1.6 이 [1] 에 있으면, 1,700 이 [2] 에 **없어도** 통과한다

**인용은 집합이 아니라 대응이다.** `[2]` 는 *그 문장*이 *그 근거*에서 나왔다는 주장이고,
검증은 그 대응 단위로 해야 한다. 이 파일이 그 단위를 본다.

## 무엇을 단위로 보나 — **인용 세그먼트**

프롬프트 규칙 8이 *"답 끝에 근거 번호를 `[1]` 처럼 단다"* 로 고정돼 있어, 인용은
**자기가 책임지는 구간의 끝**에 온다. 그래서 답을 `[n]` 기준으로 잘라 세그먼트로 만들고,
각 세그먼트의 숫자를 **그 세그먼트가 인용한 근거에서만** 찾는다.

    "A는 1.6이다 [1]. B는 2.0이다 [2]"
     └ 세그먼트1 = "A는 1.6이다" → [1] 에서 1.6 을 찾는다
     └ 세그먼트2 = "B는 2.0이다" → [2] 에서 2.0 을 찾는다

▲ **문장 분석이 아니라 위치 기반 근사다.** 인용이 문장 중간에 오거나 한 문장이 두 근거에
걸치면 어긋난다. 그 한계를 `not_checked` 에 적는다 — 관문의 실패 방식은 *"검사했는데
아무것도 안 걸렀다"* 와 *"고장나서 다 통과했다"* 가 구별 안 되는 것이다.

## 🔴 인용 번호는 **인덱스가 아니라 `rank`** 다

`databricks_chat._build_context` 가 `[{c.rank}]` 로 번호를 찍는데, 컨텍스트 상한에 걸려
근거가 버려지면(`dropped`) 번호가 **건너뛴다**. 그때 `contexts[n-1]` 로 대조하면
**엉뚱한 근거와 맞춰본다.** 그래서 `ranks` 를 받으면 그것으로 매핑하고,
못 받으면 인덱스로 떨어지되 **그 사실을 `not_checked` 에 남긴다.**
"""
from __future__ import annotations

import re

from rag.guards.base import Finding, GuardResult, Verdict
# 숫자 추출·표기 확장의 **정본은 `grounding`** 이다. 여기서 다시 만들지 않는다 —
# 두 관문이 다른 규칙으로 숫자를 세면 같은 답을 놓고 판정이 갈린다
from rag.guards.grounding import SAFE, _expand, _nums

CITE = re.compile(r"\[(\d{1,2})\]")

# 🔴 **검증에서 빼는 것 — 감사 2026-09-15 에서 오탐 원인 셋을 실제로 잡았다.**
#
#   ① 연도       "25년 8월 전망에서 **2026년** 실업률은…" — 연도는 **인용할 사실이 아니라
#                문맥**이다. 그 근거가 26년 표여도 본문에 `2026` 이 안 적혀 있을 수 있다.
#                ▲ 대신 **연도 자체가 답인 문항**(몇 년에?)은 검증을 못 한다 — `not_checked` 에 적는다
#   ② 출처 헤더  생성기가 근거에 `[3] (2026-08 p.7 · prose)` 를 붙이는데 모델이 이걸
#                답에 **복사**한다. 그러면 `-08` 이 숫자로 읽혀 "근거에 없는 값" 이 된다
#   ③ 깨진 표기  파서가 표 머리를 `20266)` 로 깨뜨리면 `2026` 이 숫자로 안 읽힌다.
#                🔴 **글자 검색으로 구제하려다 철회했다** — `2.0` 이 차트 뭉갬 텍스트
#                `1.92.02.1` 안에서 우연히 맞아 **진짜 오인용(V28)을 삼켰다.**
#                **D-028 이 이미 금지한 것이다**: 숫자를 부분 문자열로 찾지 않는다.
#                ⇒ 깨진 표기는 **구제하지 않고 오탐으로 남긴다.** 고칠 자리는 파서다
YEAR = re.compile(r"^(19|20)\d{2}$")
SRC_HEAD = re.compile(r"\(\s*\d{4}-\d{2}\s+p\.\s*\d+[^)]*\)")


def _verifiable(nums: list[str], q_nums: set[str]) -> tuple[list[str], int]:
    """검증 대상 숫자와 **연도라서 건너뛴 개수**를 같이 낸다.

    🔴 조용히 빼면 *"못 잰 것"* 이 안 보인다. `[실측]` Q48 은 `2015~2019년 설립 기업` 처럼
    **연도가 값 그 자체**인데 이 규칙이 통째로 삼켰다 — 그 사실이 숫자로 드러나야 한다.
    """
    keep, skipped = [], 0
    for n in nums:
        if n in SAFE or n in q_nums:
            continue
        if YEAR.match(n):
            skipped += 1
            continue
        keep.append(n)
    return keep, skipped


def _segments(answer: str) -> list[tuple[str, list[int]]]:
    """답을 `[n]` 기준으로 잘라 `(본문, 인용번호들)` 목록으로. **마지막 잔여도 남긴다.**

    연속 인용 `[1][2]` 는 한 세그먼트가 둘을 인용한 것으로 본다.
    """
    out: list[tuple[str, list[int]]] = []
    pos, buf_start = 0, 0
    text = answer or ""
    while True:
        m = CITE.search(text, pos)
        if m is None:
            break
        cites = [int(m.group(1))]
        end = m.end()
        # 붙어 있는 인용을 모두 흡수한다 — `[1][2]` · `[1] [2]`
        while True:
            m2 = CITE.match(text, end) or CITE.match(text, end + 1 if text[end:end + 1] == " " else end)
            if m2 is None:
                break
            cites.append(int(m2.group(1)))
            end = m2.end()
        out.append((CITE.sub(" ", text[buf_start:m.start()]), cites))
        pos = buf_start = end
    tail = CITE.sub(" ", text[buf_start:]).strip()
    if tail:
        out.append((tail, []))          # 인용 없이 끝난 구간 — 이것도 검사 대상이다
    return out


def check_citations(answer: str, contexts: list[tuple[str, str]],
                    *, ranks: list[int] | None = None,
                    query: str = "") -> GuardResult:
    """`contexts` 는 `(chunk_id, 본문)` 목록.

    `ranks` 는 각 컨텍스트에 **실제로 찍힌 번호**다. 주면 그것으로 매핑하고,
    안 주면 `1..n` 으로 가정한다(그 가정을 `not_checked` 에 적는다).
    """
    idx_by_num = ({r: i for i, r in enumerate(ranks)} if ranks
                  else {i + 1: i for i in range(len(contexts))})
    r = GuardResult(
        guard="citation",
        checked=["citation_in_range", "segment_number_supported", "uncited_number"],
        not_checked=[
            "🔴 **세그먼트 경계는 위치 근사다** — 인용이 문장 중간에 오거나 한 문장이 두 근거에 "
            "걸치면 어긋난다. 문장 파싱이 아니다",
            "서술의 사실성 — 숫자 없는 주장의 출처는 규칙으로 못 잰다 (judge 의 몫)",
            "근거가 **맞는** 근거인가 — 숫자가 거기 있느냐만 본다. 같은 숫자가 다른 맥락으로 "
            "있으면 통과한다",
            "계산으로 유도한 값 — 근거의 두 수를 더한 값은 '없는 숫자' 로 잡힌다 (grounding 과 같은 한계)",
            "🔴 **연도는 검증하지 않는다** — 문맥 서술이라 오탐이 많아서 뺐다. "
            "따라서 **연도 자체가 답인 문항**(몇 년에?)의 인용은 못 잰다",
            "🔴 **파서가 깨뜨린 표기는 오탐으로 남는다** — `20266)` 안의 `2026` 을 못 찾는다. "
            "글자 검색으로 구제하면 D-028 위반(우연 일치)이라 하지 않는다. 고칠 자리는 파서다",
        ])
    if not ranks:
        r.not_checked.append(
            "🔴 **인용 번호를 인덱스로 가정했다** — 생성기는 `rank` 를 찍는다. "
            "컨텍스트 상한에 걸려 근거가 버려지면(`dropped`) 번호가 건너뛰어 **엉뚱한 근거와 대조한다.** "
            "`ranks` 를 넘기면 이 가정이 사라진다")

    q_nums = set(_nums(query))          # 질의를 되풀이한 숫자는 인용 대상이 아니다
    # 모델이 복사해 온 근거 출처 헤더를 지운다 — 안 지우면 `-08` 이 답의 숫자가 된다
    segs = _segments(SRC_HEAD.sub(" ", answer or ""))
    n_seg_checked = n_seg_ok = 0
    n_cites = n_bad_range = n_year = 0

    for body, cites in segs:
        nums, skipped = _verifiable(_nums(body), q_nums)
        n_year += skipped
        n_cites += len(cites)

        bad = [c for c in cites if c not in idx_by_num]
        n_bad_range += len(bad)
        for c in bad:
            r.findings.append(Finding(
                rule="citation_out_of_range", verdict=Verdict.WARN, where="answer",
                detail=f"[{c}] 는 없는 번호다 — 근거 번호는 {sorted(idx_by_num)} 뿐",
                evidence=body.strip()[:80]))

        if not nums:
            continue                    # 숫자 없는 세그먼트는 규칙으로 검증할 수 없다

        if not cites:
            # 🔴 수치를 말하면서 출처를 안 달았다. 프롬프트 규칙 8 위반이자 추적 불가
            r.findings.append(Finding(
                rule="uncited_number", verdict=Verdict.WARN, where="answer",
                detail=f"인용 없이 수치를 말한다: {nums}",
                evidence=body.strip()[:80]))
            continue

        # 이 세그먼트가 인용한 근거**만** 본다 — 여기가 grounding 과 갈리는 지점
        pool: set[str] = set()
        for c in cites:
            i = idx_by_num.get(c)
            if i is not None and 0 <= i < len(contexts):
                pool |= set(_nums(contexts[i][1]))
        pool = _expand(pool)

        n_seg_checked += 1
        missing = [n for n in nums if n not in pool]
        if missing:
            r.findings.append(Finding(
                rule="citation_unsupported", verdict=Verdict.WARN, where="answer",
                detail=f"인용 {cites} 가 이 값을 담고 있지 않다: {missing}",
                evidence=body.strip()[:80]))
        else:
            n_seg_ok += 1

    r.stats = {
        "segments": len(segs), "citations": n_cites,
        "out_of_range": n_bad_range,
        # 🔴 **검증 가능한 것만 분모로 쓴다** — 숫자 없는 세그먼트를 분모에 넣으면
        # 서술형 답이 많을수록 정밀도가 좋아 보인다
        "verifiable_segments": n_seg_checked,
        "supported_segments": n_seg_ok,
        "citation_precision": round(n_seg_ok / n_seg_checked, 4) if n_seg_checked else None,
        "uncited_number_segments": sum(1 for f in r.findings if f.rule == "uncited_number"),
        # 🔴 **못 잰 것을 센다** — 연도가 값인 문항(Q48)은 이 숫자 안에 숨는다
        "year_skipped": n_year,
    }
    if r.findings:
        r.verdict = Verdict.WARN
    return r
