"""F3 · F4 — **답이 근거에 서 있나.** 오늘 가장 값진 관문이다.

🔴 **왜 필요한가 — 실측 2026-09-15 (V32).** 검색이 근거를 못 준 상태에서 생성기가
추론으로 메웠다:

    "경상수지 흑자가 1,300억달러이고 상품수지가 흑자이므로 **1,300억달러보다 클 것이다**"

논리는 맞고 답은 틀렸다(실제 1,386). **그럴듯한 오답이 가장 비싼 실패다** —
사용자가 속는다. 프롬프트로 금지해도 지켜진다는 보장이 없으므로 **출력을 검사한다.**

두 가지를 본다. 둘 다 **결정적**이다.

  F4 **근거 일치**  답의 숫자가 근거에 있나. 없으면 지어낸 것이다
  F3 **인용 검증**  `[n]` 이 실제로 있는 번호인가 · 그 근거가 그 숫자를 담고 있나

▲ **숫자만 본다.** 서술의 사실성은 규칙으로 못 잰다 — 그건 judge 의 몫이고
`not_checked` 에 적는다. **여기서 통과했다고 답이 맞는 것이 아니다.**
"""
from __future__ import annotations

import re

from rag.guards.base import Finding, GuardResult, Verdict

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# 🔴 **추론 표지.** `[실측]` V32 는 숫자를 지어내지 않았다 — `1,300` 은 근거에 있었다.
# 지어낸 것은 **주장**이다: *"경상수지가 1,300이고 상품수지가 흑자**이므로**
# 1,300**보다 클 것이다**"*. 숫자 대조만으로는 못 잡는다.
#
# 그래서 **근거에서 값을 유도하는 말투**를 따로 본다. 두 조각이 같이 나와야 걸린다 —
#   ① 인과·전제 연결 (`~이므로`·`따라서`)   ② 비교·추정 귀결 (`~보다 크다`·`~일 것이다`)
# 하나만으로는 정상 서술에도 흔해서 오탐이 많다.
INFER_CAUSE = re.compile(r"이므로|하므로|때문에|따라서|그러므로|감안하면|고려하면")
INFER_CONCL = re.compile(r"보다\s*(클|작을|많을|적을|높을|낮을)|것으로\s*(보인다|추정)|"
                         r"일\s*것이다|으로\s*추정된다|짐작|유추")
CITE = re.compile(r"\[(\d{1,2})\]")
# 근거에서 온 게 아니어도 되는 숫자 — 인용 번호·연도 같은 흔한 것
SAFE = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}


def _nums(t: str) -> list[str]:
    return [m.group().replace(",", "") for m in NUM.finditer(t or "")]


def _expand(nums: set[str]) -> set[str]:
    """근거 숫자의 **같은 값 다른 표기**를 넓힌다. `[실측 2026-09-15]` 오탐 3부류를 잡는다.

      ① 연도 확장  `26` ↔ `2026` · `25` ↔ `2025`
         답이 `2026년` 이라 쓰고 근거가 `26년` 이면 **지어낸 게 아니다**(V02·V05)
      ② 부호       `-361` ↔ `361`
         근거는 `-361`, 답은 `적자 361` — 같은 값이다(V33 · 규칙 채점에서도 같은 자리에서 틀렸다)

    ▲ **넓히면 못 잡는 것도 는다.** 진짜로 `2026` 을 지어낸 경우가 통과한다 —
    이 관문이 `WARN` 인 이유이기도 하다. 차단이 아니라 표시다.
    """
    out = set(nums)
    for n in list(nums):
        if n.startswith("-"):
            out.add(n[1:])                     # -361 → 361
        else:
            out.add("-" + n)                   # 361 → -361 (반대 방향도)
        if n.isdigit():
            if len(n) == 2:
                out |= {"19" + n, "20" + n}    # 26 → 2026
            elif len(n) == 4 and n[:2] in ("19", "20"):
                out.add(n[2:])                 # 2026 → 26
    return out


def citation_rank_map(contexts, ranks: list[int] | None) -> dict[int, int]:
    """Explicit ranks must align one-to-one; None alone means positional legacy mode."""
    if ranks is None:
        return {i + 1: i for i in range(len(contexts))}
    if len(ranks) != len(contexts) or len(set(ranks)) != len(ranks) or any(r < 1 for r in ranks):
        raise ValueError("citation ranks must be positive, unique and aligned with contexts")
    return {r: i for i, r in enumerate(ranks)}


def check_grounding(answer: str, contexts: list[tuple[str, str]],
                    query: str = "",
                    *, ignore_citation_markers: bool = True,
                    ranks: list[int] | None = None) -> GuardResult:
    """`contexts` 는 `(chunk_id, 본문)` 목록. 순서가 인용 번호 `[1]`, `[2]` 순이다.

    🔴 **질의의 숫자도 근거로 친다.** `[실측]` `"26년 상품수지는…"` 처럼 **사용자가 물은
    값을 되풀이**하는 것은 지어낸 게 아니다. 안 그러면 연도마다 오탐이 난다.
    """
    r = GuardResult(
        guard="grounding",
        checked=["answer_numbers_in_context", "citation_index_valid", "citation_has_number",
                 "inference_from_context"],
        not_checked=[
            "서술의 사실성 — 숫자가 아닌 주장은 규칙으로 못 잰다 (judge 의 몫)",
            "단위·기간의 정합 — `1,386억달러` 가 연간인지 반기인지는 못 본다",
            "근거가 **맞는** 근거인지 — 여기서는 **있느냐**만 본다",
            "🔴 **계산으로 유도한 값** — 근거의 두 수를 더한 값은 '없는 숫자'로 잡힌다. "
            "실측 V26: `0.2+0.1+0.1=0.4` 가 오탐. **원리적 한계다**",
            "추론 표지가 없는 추론 — 말투를 바꾸면 빠져나간다. **휴리스틱이다**",
        ])
    rank_to_index = citation_rank_map(contexts, ranks)
    body = CITE.sub(" ", answer) if ignore_citation_markers else answer
    a_nums = [n for n in _nums(body) if n not in SAFE]
    ctx_nums = set(_nums(query))          # 질의에서 온 숫자는 지어낸 것이 아니다
    for _, c in contexts:
        ctx_nums |= set(_nums(c))
    ctx_nums = _expand(ctx_nums)          # 연도·부호 표기 차이를 흡수한다

    # ── F4 근거 일치 ────────────────────────────────────────────────────
    missing = [n for n in a_nums if n not in ctx_nums]
    for n in dict.fromkeys(missing):
        i = body.find(n if "." in n or len(n) < 4 else n)     # 위치는 참고용
        r.findings.append(Finding(
            rule="ungrounded_number", verdict=Verdict.WARN, where="answer",
            detail=f"근거에 없는 숫자: {n}",
            evidence=body[max(0, i - 30):i + 30][:80] if i >= 0 else ""))

    # ── F4-b 추론 탐지 ──────────────────────────────────────────────────
    # 🔴 근거의 값에서 **답을 유도한** 경우. 숫자는 근거에 있으므로 위 검사를 통과한다
    c_hit, n_hit = INFER_CAUSE.search(body), INFER_CONCL.search(body)
    if c_hit and n_hit:
        lo = min(c_hit.start(), n_hit.start()); hi = max(c_hit.end(), n_hit.end())
        r.findings.append(Finding(
            rule="inferred_value", verdict=Verdict.WARN, where="answer",
            detail=f"근거에서 값을 유도한 것으로 보인다 ({c_hit.group()} … {n_hit.group()})",
            evidence=body[max(0, lo - 20):hi + 20][:110]))

    # ── F3 인용 검증 ────────────────────────────────────────────────────
    cites = [int(m.group(1)) for m in CITE.finditer(answer or "")]
    bad_idx = sorted({c for c in cites if c not in rank_to_index})
    for c in bad_idx:
        r.findings.append(Finding(
            rule="citation_out_of_range", verdict=Verdict.WARN, where="answer",
            detail=f"[{c}] — 근거 번호는 {sorted(rank_to_index)} 뿐"))

    # 인용한 근거가 답의 숫자를 하나라도 담고 있나 — 엉뚱한 근거를 단 경우
    # 🔴 숫자 없는 답(서술형)에는 인용 대조를 하지 않는다 — 무의미하고 오탐만 난다(Q47)
    if cites and a_nums:
        cited_nums = set()
        for c in cites:
            if c in rank_to_index:
                cited_nums |= set(_nums(contexts[rank_to_index[c]][1]))
        if not (set(a_nums) & cited_nums):
            r.findings.append(Finding(
                rule="citation_mismatch", verdict=Verdict.WARN, where="answer",
                detail=f"인용 {sorted(set(cites))} 가 답의 숫자를 담고 있지 않다"))

    r.stats = {"answer_numbers": len(a_nums), "ungrounded": len(missing),
               "inferred": bool(c_hit and n_hit),
               "citations": sorted(set(cites)), "contexts": len(contexts),
               "grounded_ratio": (1 - len(missing) / len(a_nums)) if a_nums else 1.0}
    if r.findings:
        r.verdict = Verdict.WARN
    return r
