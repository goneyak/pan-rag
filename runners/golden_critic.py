#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/19_golden_critic.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""03 골든셋 — **적대 검토.** 문항이 스스로 모순되거나 못 재는 자리를 짚는다. 코퍼스 독립이다.

    python 19_golden_critic.py --golden eval/golden/v3/queries.jsonl \
        --items eval/golden/v3/items.jsonl --targets eval/golden/v3/targets.json

`15_golden_audit` 과 무엇이 다른가 — 감사는 **집합의 성질**(배분·편중·이식성)을 본다.
이건 **문항 하나하나가 말이 되는가**를 본다. 둘 다 필요하다.

⚠️ **이 스크립트가 못 하는 것을 먼저 적는다.** 규칙으로는 못 잡는 게 있다.
   · 질문이 정말 그 능력을 재는가 — 읽어야 나온다
   · 정답이 애매한가 — 도메인을 알아야 한다
   · 문항이 실사용 질의를 닮았는가 — 로그가 있어야 한다
   그래서 이건 **사람·모델 검토를 대체하지 않고 앞에 놓는다.** 기계가 잡을 것을 먼저 걷어내
   사람이 판단할 것만 남기는 자리다.

규칙으로 잡는 것 여덟 가지 — 전부 **이 프로젝트에서 실제로 났던 형태**다.
"""
from __future__ import annotations
import argparse, collections, json, pathlib, re, sys

# ⚠️ 이 유형 이름들은 **두 가지 다른 능력을 덮는다.** 실측으로 드러난 것이다.
#   temporal  = 시점 **필터**(과거 호를 골라낸다 · 문서 1개)  |  시점 **궤적**(여러 호를 잇는다)
#   crossref  = 문서 **내** 교차(본문+BOX)                  |  문서 **간** 교차(두 호)
# 그래서 gold_docs 개수만으로 결함을 판정할 수 없다. 대신 **어느 쪽인지 나뉘어 있나**를 본다 —
# 한 유형 안에 둘이 섞여 있으면 "temporal 8/8" 이 나와도 무엇이 잘 되는지 모른다.
DUAL_MEANING_TYPES = {"crossref", "temporal", "crossref_chart"}


def load(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p and p.exists() else []


def nums(s: str) -> set:
    """문장에서 수치를 뽑는다 — 질문이 정답을 흘렸는지 보는 데 쓴다."""
    return set(re.findall(r"-?\d[\d,]*\.?\d*", s or ""))


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 적대 검토 — 문항 단위")
    ap.add_argument("--golden", required=True, type=pathlib.Path)
    ap.add_argument("--items", type=pathlib.Path, help="명세 파일(있으면 근거 좌표까지 본다)")
    ap.add_argument("--targets", type=pathlib.Path)
    ap.add_argument("--max-per-page", type=int, default=3,
                    help="한 페이지에 문항이 이보다 많으면 상관 다발 경고")
    a = ap.parse_args()

    G = load(a.golden)
    I = {x["id"]: x for x in load(a.items)}
    T = json.loads(a.targets.read_text()) if a.targets and a.targets.exists() else {}
    if not G:
        sys.exit("✗ 평가셋이 비었다")
    F = []                                   # (심각도, 문항, 무엇, 왜)

    def flag(sev, qid, what, why):
        F.append((sev, qid, what, why))

    print(f"■ 적대 검토  {a.golden}  {len(G)}문항\n")

    # ── 1 유형이 선언한 의미와 근거가 맞나 ───────────────────────────────
    # 목표 파일이 `type_docs` 로 선언하면 그걸로 검사한다. 선언이 없으면 **혼재만** 본다 —
    # 이름 하나가 두 능력을 덮으면 "temporal 8/8" 이 무엇이 잘 되는지 못 말한다
    DECL = {k: v for k, v in ((T.get("axis_a_type") or {}).get("type_docs") or {}).items()
            if not k.startswith("_")}
    if DECL:
        # 선언에 없는 유형은 조용히 통과하면 안 된다 — 옛 판본의 유형명이 그대로 남는 자리다
        unknown = sorted({it.get("type") for it in G} - set(DECL) - set(
            (T.get("axis_a_type") or {}).get("targets") or {}))
        for t in unknown:
            ids = sorted(x["id"] for x in G if x.get("type") == t)
            flag("WARN", "·".join(ids[:5]) + ("…" if len(ids) > 5 else ""),
                 f"유형 `{t}` 이 목표 파일에 없다 ({len(ids)}문항)",
                 "옛 판본의 유형명이거나 오타다. 목표에 없으면 배분·검사 어디에도 안 잡힌다")
        # 선언은 있는데 그 유형만 빠진 경우 — 혼재라도 본다
        for t in sorted({it.get("type") for it in G} - set(DECL)):
            g = {1: [], 2: []}
            for it in G:
                if it.get("type") == t and it.get("gold_docs"):
                    g[1 if len(it["gold_docs"]) < 2 else 2].append(it["id"])
            if g[1] and g[2]:
                flag("WARN", f"{t} 유형 전체",
                     f"단일 문서 {len(g[1])}개 · 다중 문서 {len(g[2])}개가 섞여 있다",
                     f"단일={sorted(g[1])[:4]} 다중={sorted(g[2])[:4]} — "
                     "`type_docs` 에 이 유형의 의미를 선언하면 문항 단위로 검사한다")
        for it in G:
            t, docs, n = it.get("type"), it.get("gold_docs") or [], len(it.get("gold_docs") or [])
            want = DECL.get(t)
            if want == "multi" and n < 2:
                flag("BLOCK", it["id"], f"{t} 는 문서 2개 이상을 요구하는데 {n}개",
                     "이름이 선언한 능력을 이 문항이 안 잰다. 근거를 늘리거나 유형을 바꾼다")
            elif want == "single" and n > 1:
                flag("WARN", it["id"], f"{t} 는 문서 1개가 정상인데 {n}개",
                     "다중 문서 유형으로 라벨해야 하는 문항일 수 있다")
    else:
        mixed = collections.defaultdict(lambda: {1: [], 2: []})
        for it in G:
            t, docs = it.get("type"), it.get("gold_docs") or []
            if t in DUAL_MEANING_TYPES and docs:
                mixed[t][1 if len(docs) < 2 else 2].append(it["id"])
        for t, g in mixed.items():
            if g[1] and g[2]:
                flag("WARN", f"{t} 유형 전체",
                     f"단일 문서 {len(g[1])}개 · 다중 문서 {len(g[2])}개가 **섞여 있다**",
                     f"단일={sorted(g[1])[:4]} 다중={sorted(g[2])[:4]} — 같은 이름인데 재는 능력이 다르다. "
                     "목표 파일에 `type_docs` 를 선언하면 문항 단위로 검사한다")
    for it in G:
        t, docs = it.get("type"), it.get("gold_docs") or []
        if t in ("no_answer", "false_premise") and it.get("answerable") and not docs:
            flag("WARN", it["id"], f"{t} · answerable 인데 gold_docs 없음",
                 "기록과 채점기가 어긋난다 — 분모에서 조용히 빠진다")

    # ── 2 질문이 정답을 흘림 ─────────────────────────────────────────────
    for it in G:
        qn, an = nums(it.get("q", "")), nums(str(it.get("answer") or ""))
        leak = qn & an
        # 연도(2024~2027)는 질문에 들어가는 게 정상이다 — 대상 시점을 가리킨다
        leak = {x for x in leak if not re.fullmatch(r"20[2-3]\d", x.replace(",", ""))}
        if leak:
            flag("WARN", it["id"], f"질문에 정답 수치가 있다: {sorted(leak)}",
                 "검색이 아니라 문자열 매칭을 재게 된다. 값을 빼고 묻는다")

    # ── 3 무엇을 재는지 안 적힘 ──────────────────────────────────────────
    for it in G:
        if not (it.get("judge_criteria") or "").strip():
            flag("BLOCK", it["id"], "judge_criteria 없음",
                 "채점 기준이 없으면 맞았는지 아무도 못 정한다")
        elif len((it.get("judge_criteria") or "")) < 20:
            flag("WARN", it["id"], "judge_criteria 가 너무 짧다",
                 "무엇이 실패인지 없으면 관대하게 채점된다")
        if not (it.get("targets") or "").strip():
            flag("WARN", it["id"], "targets 없음",
                 "이 문항이 **무엇을 재는지** 안 적혀 있다 — 실패해도 원인을 못 잇는다")

    # ── 4 정답이 채점 기준과 안 맞음 ─────────────────────────────────────
    for it in G:
        an, jc = nums(str(it.get("answer") or "")), it.get("judge_criteria") or ""
        if an and not (an & nums(jc)):
            flag("WARN", it["id"], "정답 수치가 judge_criteria 에 없다",
                 "둘이 갈라져 있으면 채점자가 어느 쪽을 볼지 모른다")

    # ── 5 답 없음 유형인데 정답이 채워짐 ─────────────────────────────────
    for it in G:
        if it.get("type") == "no_answer" and (it.get("answer") or "").strip() and nums(str(it.get("answer"))):
            if not re.search(r"없|아니|미등재|존재하지", str(it.get("answer"))):
                flag("WARN", it["id"], "no_answer 인데 정답에 수치가 있다",
                     "기권을 재려는 문항인데 답이 있으면 유형이 틀린 것이다")

    # ── 6 상관 다발 — 한 페이지에 문항이 몰림 ────────────────────────────
    # ⚠️ 페이지 키를 **정수로 통일**한다. 앵커는 정수(11), span_loc 은 문자열("p.11") 이라
    #    그대로 세면 같은 페이지가 둘로 갈려 상관 다발을 놓친다 — 실제로 그랬다
    def pg(v):
        m = re.search(r"\d+", str(v))
        return int(m.group()) if m else None

    page = collections.defaultdict(set)
    for it in G:
        for an in (it.get("gold_anchors") or []):
            page[(an["doc"], pg(an["page"]))].add(it["id"])
        for loc in (it.get("span_loc") or []):
            q = loc.split()
            if len(q) > 1:
                page[(q[0], pg(q[1]))].add(it["id"])
    for k, qs in sorted(page.items(), key=lambda kv: -len(kv[1])):
        if len(qs) > a.max_per_page:
            flag("WARN", "·".join(sorted(qs)), f"{k[0]} {k[1]} 에 문항 {len(qs)}개",
                 "한 페이지가 실패하면 여러 문항이 같이 죽는다 — 독립 표본이 아니다")

    # ── 7 근거가 똑같은 문항 ─────────────────────────────────────────────
    sig = collections.defaultdict(list)
    for it in G:
        key = (tuple(sorted(it.get("gold_spans") or [])),
               tuple(sorted((an["doc"], an["page"], an["label"]) for an in (it.get("gold_anchors") or []))))
        if any(key):
            sig[key].append(it["id"])
    for k, qs in sig.items():
        if len(qs) > 1:
            flag("WARN", "·".join(qs), "근거가 완전히 같다",
                 "다른 것을 재는 게 맞는지 본다 — 같으면 하나는 변별력이 없다")

    # ── 8 목표에 있는데 문항이 0인 유형 ──────────────────────────────────
    if T:
        have = collections.Counter(it.get("type") for it in G)
        for t, n in (T.get("axis_a_type", {}).get("targets") or {}).items():
            if n and not have.get(t):
                flag("WARN", "—", f"`{t}` 문항 0개 (목표 {n})",
                     "그 능력은 영영 안 재진다. 못 만드는 것이면 목표에서 빼고 이유를 적는다")

    # ── 보고 ─────────────────────────────────────────────────────────────
    blocks = [f for f in F if f[0] == "BLOCK"]
    warns = [f for f in F if f[0] == "WARN"]
    for sev, qid, what, why in blocks + warns:
        print(f"  {sev:5} {qid:22} {what}")
        print(f"        → {why}")
    if not F:
        print("  ○ 규칙으로 잡히는 것 없음")
    print("\n" + "─" * 60)
    print(f"■ {'통과' if not blocks else 'BLOCK'}  (BLOCK {len(blocks)} · WARN {len(warns)})")
    print("\n  ⚠️ **이건 사람·모델 검토를 대체하지 않는다.** 기계가 잡을 것을 걷어냈을 뿐이다.")
    print("     '이 질문이 정말 그 능력을 재는가'는 읽어야 나온다")
    return 2 if blocks else 0


if __name__ == "__main__":
    sys.exit(main())
