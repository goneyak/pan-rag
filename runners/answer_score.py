"""생성된 답을 **규칙으로** 채점한다. LLM judge 를 만들기 **전에** 돌린다.

```
./run.sh ascore                       # runs/runs.answer.jsonl 을 채점
```

🔴 **왜 규칙이 먼저인가** — LLM judge 는 재보기 전엔 못 믿는다(study-rag 실측: 외부 LLM
리뷰 정확도 **59%** · D-026). 그런데 judge 를 재려면 **사람이 매긴 정답 라벨**이 있어야 한다.
규칙 채점은 결정적이라 그 라벨의 일부를 **공짜로** 만들어준다. judge 는 이것과 대조해서 잰다.

**세 축으로 본다. 판정할 수 없으면 판정하지 않는다.**

  1. **정답 수치 포함**   `expected_answer` 의 숫자가 생성에 있나 (전부 / 일부 / 없음)
  2. **오답 후보 포함**   `judge_criteria` 가 지목한 함정 값이 생성에 있나 — 있으면 🔴
  3. **기권 정합**        `answerable=False` 인데 답했나 · `True` 인데 기권했나

▲ **숫자가 없는 서술형은 `미판정`** 이다. 억지로 판정하면 그 숫자가 곧 거짓이 된다.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation import load_selected_golden                                    # noqa: E402
from golden_selection import (add_golden_selection_args,          # noqa: E402
                              golden_selection_from_args)

# 숫자 — 쉼표·소수점을 품는다. `1,700` 과 `2.9` 가 한 토큰이어야 정답과 대조된다
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


PAREN = re.compile(r"[(（\[][^)）\]]*[)）\]]")


def norm_nums(text: str) -> list[str]:
    """숫자만 뽑아 표기를 통일한다 — `1,700` 과 `1700` 을 같게 본다."""
    return [m.group().replace(",", "") for m in NUM.finditer(text or "")]


def answer_nums(expected: str) -> list[str]:
    """정답에서 **답에 해당하는 숫자만** 뽑는다.

    🔴 `[실측 2026-09-15]` 첫 판이 괄호 안까지 셌다 —
    `"1,700단위 (2026-02호 · 2026년 전망)"` 에서 `2026`·`02`·`2026` 을 정답으로 보고
    맞은 답(`1,700단위`)을 **1/4 부분정답**으로 깎았다.
    **괄호 안은 출처·조건 표기지 답이 아니다.** 괄호를 지우고 센다.

    ▲ 한계: 괄호 안에 진짜 답이 있는 문항이면 그 숫자를 놓친다. 지금 골든셋 관례는
    `값 (출처)` 이라 문제없지만, **관례가 바뀌면 이 함수가 조용히 틀린다.**
    """
    return norm_nums(PAREN.sub(" ", expected or ""))


def wrong_candidates(criteria: str, correct: list[str]) -> list[str]:
    """`judge_criteria` 에서 **오답으로 지목된 값**을 뽑는다.

    관례: *"1,700단위면 통과. 1,300(직전 전망) · 1,400(2027년)은 … 실패"*
    🔴 **'실패'·'오답'·'혼동' 뒤쪽만 본다** — 앞쪽에는 정답이 있다.
    관례가 아닌 문장은 아무것도 안 뽑는다(빈 목록). 잘못 뽑으면 정답을 오답으로 센다.
    """
    if not criteria:
        return []
    m = re.search(r"(통과[.·,]?\s*)(.*)$", criteria, re.S)
    tail = m.group(2) if m else ""
    if not re.search(r"실패|오답|혼동|틀리", tail):
        return []
    cand = [n.replace(",", "") for n in NUM.findall(tail)]
    # 🔴 **정답 숫자는 함정에서 뺀다.** 첫 판이 V08 의 정답 `0.1` 을 함정값으로 찍었다 —
    # `judge_criteria` 의 뒷부분에 정답이 다시 나오는 문장이 흔하기 때문이다
    return [c for c in cand if c not in set(correct)]


def main() -> None:
    ap = argparse.ArgumentParser(description="생성 답 규칙 채점")
    ap.add_argument("--answers", default="runs/runs.answer.jsonl")
    # 🔴 `answer_run` 과 **같은 병**이었다 `[09-21 실측]` — 경로가 앞 코퍼스 이름으로
    # 박혀 있고 `min_status` 가 `reviewed` 고정이라 **0건**이 된다. 이름을 맞춘다
    add_golden_selection_args(ap)
    ap.add_argument("--out", default="runs/runs.ascore.jsonl")
    # 🔴 **기본은 옛 규칙이다** — 기존 런이 그 판정으로 기록돼 있어 바꾸면 비교가 끊긴다.
    # 새 규약(P1 근거 있는 부재 · P2 라벨 붙은 추가 값)은 `--evaluator rule_numeric` 로 켠다 (C-17)
    ap.add_argument("--evaluator", default="legacy",
                    help="legacy | rule_numeric — rule_numeric 은 P1·P2 규약을 집행한다")
    a = ap.parse_args()

    cases = {c.case_id: c for c in
             load_selected_golden(golden_selection_from_args(a)).cases}
    rows = [json.loads(l) for l in (ROOT / a.answers).read_text().splitlines() if l.strip()]
    got = {r["case_id"]: r for r in rows}       # append 파일 — 마지막이 이긴다

    ev = None
    if a.evaluator != "legacy":
        from rag import registry
        import rag.evaluators                                       # noqa: F401
        ev = registry.get("evaluator", a.evaluator)()
        print(f"■ 채점기 — {ev.evaluator_id} v{ev.version} · **P1·P2 규약 집행**")
    out, tally = [], collections.Counter()
    print(f"{'case':6}{'유형':16}{'판정':12}{'수치':>9}  비고")
    print("-" * 96)
    for cid, r in got.items():
        c = cases.get(cid)
        if not c:
            continue
        if ev is not None:
            v = ev.score(c, r["answer"], abstained=bool(r.get("abstained")))
            verdict = {"correct": "✅정답", "partial": "▲부분", "wrong": "🔴오답",
                       "abstain_correct": "✅기권정답",
                       "abstain_wrong": "🔴기권실패"}.get(v.verdict, v.verdict)
            if not v.scorable:
                verdict = "○미판정"
            note = " · ".join(x for x in (v.note, f"규약 {v.policy}" if v.policy else "") if x)
            tally[verdict] += 1
            print(f"{cid:6}{c.type[:14]:16}{verdict:12}{len(v.matched):>9}  {note}")
            out.append({"case_id": cid, "verdict": v.verdict, "scorable": v.scorable,
                        "policy": v.policy, "matched": list(v.matched),
                        "missed": list(v.missed), "traps": list(v.traps),
                        "extra": list(v.extra), "note": v.note})
            continue
        exp_n = answer_nums(c.expected_answer or "")
        ans_n = set(norm_nums(r["answer"]))
        wrong = [w for w in wrong_candidates(c.judge_criteria or "", exp_n) if w in ans_n]
        hit = [n for n in exp_n if n in ans_n]

        # ── 판정 ────────────────────────────────────────────────────────
        if not c.answerable:
            verdict = "✅기권정답" if r["abstained"] else "🔴기권실패"
            note = "answerable=False"
        elif not exp_n:
            verdict = "○미판정"                # 서술형 — 규칙이 못 잰다
            note = "정답에 숫자 없음 → LLM judge 필요"
        elif r["abstained"]:
            verdict = "🔴과잉기권"
            note = "답이 있는데 기권했다"
        elif len(hit) == len(exp_n):
            verdict = "✅정답"
            note = ""
        elif hit:
            verdict = "▲부분"
            note = f"{len(hit)}/{len(exp_n)} 일치"
        else:
            verdict = "🔴오답"
            note = ""
        if wrong:
            note = (note + " · " if note else "") + f"🔴함정값 {wrong}"
        tally[verdict] += 1
        if wrong:
            tally["🔴함정값포함"] += 1

        print(f"{cid:6}{c.type:16}{verdict:12}{len(hit)}/{len(exp_n):<7}  {note}")
        out.append({"case_id": cid, "type": c.type, "verdict": verdict,
                    "expected_nums": exp_n, "hit_nums": hit,
                    "wrong_hit": wrong, "abstained": r["abstained"]})

    n = len(out)
    judged = n - tally["○미판정"]
    print(f"\n■ 규칙 판정 {judged}/{n}건 (미판정 {tally['○미판정']})")
    for k, v in tally.most_common():
        print(f"   {k:14} {v:>3}")
    ok = tally["✅정답"] + tally["✅기권정답"]
    if judged:
        print(f"\n▶ **규칙 기준 정답률 {ok}/{judged} = {ok/judged*100:.0f}%**")
        print("   ▲ 미판정은 뺀 값이다. 서술형이 빠져 있으므로 **전체 정확도가 아니다**")
    (ROOT / a.out).write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
