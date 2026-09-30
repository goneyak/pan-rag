#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/11_golden_brief.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""03 골든셋 — 문항을 쓰기 직전에 **작성 지시문**을 만든다. 코퍼스 독립이다.

    python 10_golden_material.py --parsed data/parsed/databricks --exclude 2026-08 \
        --out eval/golden/v2/material.json
    python 11_golden_brief.py --targets eval/golden/v2/targets.json \
        --material eval/golden/v2/material.json --current eval/golden/v2/items.jsonl \
        --out eval/golden/v2/BRIEF.md

**왜 있나** — 문항을 쓰는 건 사람·모델이고 코드가 대신 못 한다. 그런데 *무엇을 지켜야 하는지*는
지금까지 문서 네 곳에 흩어져 있어서, 쓰는 시점에 아무도 안 읽었다.
실제로 이 프로젝트에서 표 앵커에 값을 1개만 넣어 **행 유일성 41%** 짜리 초안이 나왔고,
나중에 측정해서야 3개가 필요하다는 걸 알았다. **조건을 몰라서 틀렸고 측정으로 잡은 것**이다.

이 스크립트는 그 조건을 쓰기 **직전에** 한 장으로 모아준다. 그리고 같은 목표 파일을
`15_golden_audit.py` 가 검사에 쓴다 — 지시와 검사가 같은 정본을 본다.

  targets.json  →  BRIEF.md (쓰는 사람이 읽는다)  →  items.jsonl  →  15_golden_audit (같은 targets.json)

지시문에 담는 것 네 가지.
  1 무엇이 부족한가   유형 축 · **근거 구조 축**(코퍼스를 대표하는가)
  2 어디를 볼까       재료 발췌가 찾은 후보 자리 — 부족한 유형 쪽을 앞에 놓는다
  3 어디를 피할까     구조 함정 + 목표 파일의 avoid
  4 무엇을 지킬까     제약. **전부 실측 근거를 달아서** 적는다 — 근거 없는 규칙은 안 지켜진다
"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

L = []                       # 지시문 줄을 쌓는다
def w(s: str = "") -> None:
    L.append(s)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    if not p or not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="문항 작성 지시문 생성")
    ap.add_argument("--targets", required=True, type=pathlib.Path, help="목표·제약 정본")
    ap.add_argument("--material", type=pathlib.Path, help="10_golden_material 산출 json")
    ap.add_argument("--current", type=pathlib.Path, help="지금까지 쓴 items.jsonl (없으면 처음부터)")
    ap.add_argument("--out", type=pathlib.Path, help="안 주면 표준출력")
    ap.add_argument("--top", type=int, default=6, help="후보 자리를 유형당 몇 개까지 보일 것인가")
    a = ap.parse_args()

    T = json.loads(a.targets.read_text())
    M = json.loads(a.material.read_text()) if a.material and a.material.exists() else {}
    cur = load_jsonl(a.current)

    w(f"# 문항 작성 지시문 — {T.get('version','?')}")
    w()
    w(f"> `{a.targets}` 가 정본이다. 이 지시문은 거기서 생성됐고, "
      f"`15_golden_audit.py` 가 **같은 파일로 검사**한다.")
    w(f"> 지금 {len(cur)}문항 / 목표 {T.get('n_target','?')}문항. {T.get('n_why','')}")
    w()

    # ── 1. 무엇이 부족한가 ────────────────────────────────────────────────
    w("## 1. 무엇이 부족한가")
    w()
    tg = T["axis_a_type"]["targets"]
    have = collections.Counter(i.get("type") for i in cur)
    w("### 축 A · 질문 유형 — 어떤 능력을 재는가")
    w()
    w("| 유형 | 지금 | 목표 | 더 써야 할 것 |")
    w("|---|---|---|---|")
    need = []
    for t, n in sorted(tg.items(), key=lambda kv: -(kv[1] - have.get(kv[0], 0))):
        d = n - have.get(t, 0)
        if d > 0:
            need.append((t, d))
        w(f"| `{t}` | {have.get(t,0)} | {n} | {'**+' + str(d) + '**' if d > 0 else '충족'} |")
    w()
    if need:
        w("**우선순위** — " + " · ".join(f"`{t}` +{d}" for t, d in need[:6]))
        w()

    # ── 축 B — 이 축이 v1 에서 통째로 빠져 있었다 ─────────────────────────
    B = T.get("axis_b_evidence", {})
    if B:
        w("### 축 B · 근거가 놓인 문서 구조 — 코퍼스를 대표하는가")
        w()
        w(f"> {B.get('_why','')}")
        w()
        ev = collections.Counter()
        for i in cur:
            for e in i.get("evidence") or []:
                ev["table" if "label" in e else "text/footnote"] += 1
        share = B.get("corpus_share_pct", {})
        tgt = B.get("target_share_pct", {})
        w("| 구조 | 코퍼스 문자비중 | 목표 비중 | 왜 다른가 |")
        w("|---|---|---|---|")
        for k in tgt:
            why = B.get("deviation_why", {}).get(k, "")
            w(f"| `{k}` | {share.get(k,'—')}% | {tgt[k]}% | {why} |")
        w()
        w("⚠️ **근거를 표에만 몰지 않는다.** 본문·각주·그림에도 정답이 있어야 "
          "그 코퍼스를 대표하는 계측기가 된다.")
        w()

    # ── 2. 어디를 볼까 ────────────────────────────────────────────────────
    if M:
        w("## 2. 어디를 볼까 — 재료 발췌가 찾은 자리")
        w()
        for key, label in (("dense_table", "표가 몰린 페이지"),
                           ("dense_footnote", "각주가 몰린 페이지")):
            rows = M.get(key) or []
            if rows:
                w(f"**{label}** — " + " · ".join(
                    f"`{r['doc']} p.{r['page']}`({r['chars']:,}자)" for r in rows[:a.top]))
                w()
        cross = M.get("cross_doc_labels") or []
        if cross:
            w("**여러 호에 반복되는 지표** — 시점·교차 문항은 이것으로만 성립한다")
            w()
            w("　" + " · ".join(f"`{c['label']}`({len(c['docs'])}호)" for c in cross[:10]))
            w()

    # ── 3. 어디를 피할까 ──────────────────────────────────────────────────
    w("## 3. 어디를 피할까")
    w()
    for s in T.get("avoid", []):
        w(f"- {s}")
    if M:
        for key, label, fmt in (
            ("trap_headerless", "열 머리가 떨어져 나간 표",
             lambda r: f"`{r['doc']} p.{r['page']}`"),
            ("trap_digit", "자릿수가 튀는 값 — 소수점 누락 의심",
             lambda r: f"`{r['label']}` " + " ".join(
                 f"{s['doc']} p.{s['page']}={s['value']}" for s in r["suspect"][:2])),
        ):
            rows = M.get(key) or []
            if rows:
                w(f"- **{label}** ({len(rows)}곳) — " +
                  " · ".join(fmt(r) for r in rows[:4]))
    w()

    # ── 4. 무엇을 지킬까 ──────────────────────────────────────────────────
    w("## 4. 무엇을 지킬까")
    w()
    w("**전부 실측 근거가 있는 값이다.** 근거를 같이 읽어야 지켜진다.")
    w()
    for k, v in (T.get("constraints") or {}).items():
        if k.startswith("_"):
            continue
        val = v.get("value") if isinstance(v, dict) else v
        why = v.get("why", "") if isinstance(v, dict) else ""
        w(f"- **`{k}` = {json.dumps(val, ensure_ascii=False)}**  \n  {why}")
    w()

    # ── 5. 어떻게 적을까 ──────────────────────────────────────────────────
    w("## 5. 어떻게 적을까 — `items.jsonl` 한 줄")
    w()
    w("근거를 적는 방식이 둘이다. **표는 문장으로 적지 않는다** — "
      "표를 평문으로 펴는 방식은 파서마다 달라, 한 파서의 문자열을 정답으로 굳히면 "
      "파서를 바꾸는 순간 그 문항이 죽는다.")
    w()
    w("| 근거가 있는 곳 | 어떻게 |")
    w("|---|---|")
    w('| 본문 · 각주 | `{"doc":…,"page":…,"quote":"원문 문장 그대로"}` |')
    w('| 표 | `{"doc":…,"page":…,"label":"행 이름","values":["정답값","행특정값","행특정값"]}` |')
    w()
    w("```json")
    w(json.dumps({
        "id": "Q44", "type": "table", "difficulty": "hard",
        "q": "25년 11월 전망은 이듬해 세계 경제가 몇 % 자란다고 깔고 갔어?",
        "answer": "2.9% (2026년 연간)",
        "targets": "전제 표와 국내 표가 둘 다 헤더 없이 같은 페이지에 있다",
        "judge_criteria": "2.9%면 통과. 1.8%(국내 GDP)면 표 오선택으로 실패",
        "evidence": [{"doc": "2025-11", "page": 11,
                      "label": "세계경제 성장률", "values": ["2.9", "3.3", "3.4"]}],
        "source": "2025-11 p.11 전망의 주요 전제",
    }, ensure_ascii=False, indent=1))
    w("```")
    w()
    w("쓰고 나면 `12_golden_build.py` 가 근거가 실재하는지 확인하고, "
      "`15_golden_audit.py` 가 위 제약을 검사한다. **둘 다 통과해야 측정에 쓴다.**")

    text = "\n".join(L) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
        print(f"→ {a.out}  {len(L)}줄")
        print(f"   부족한 유형 {len(need)}종" + (f" · 후보 자리 {len(M.get('dense_table') or [])+len(M.get('dense_footnote') or [])}곳" if M else " · 재료 없음(--material 를 주면 후보 자리도 싣는다)"))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
