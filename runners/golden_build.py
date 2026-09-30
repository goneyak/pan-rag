#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/12_golden_build.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
#
# 🔴 **갈라졌다 — 2026-09-21. 배포본만 고치기로 한 결정이다(사용자).**
#   정본(personal/study-rag)은 아직 안 고쳤다. **재복사하면 아래 수정이 되돌아간다.**
#   갈라진 곳: `answerable` 이 작성자 선언과 **어긋나면 말한다**(값은 계약대로 근거 유무).
#   갈라진 곳 ②: **판정 코어를 `rag/evaluation/parser_fidelity.py` 로 승격**했다
#   (2026-09-21). 이 파일은 그 코어를 부르는 **CLI** 가 됐다 — Parsing QA 게이트가
#   같은 계측기를 쓰되 stdout 을 파싱하지 않게 하려는 것이다.
#   ▲ 그래서 **더는 stdlib 독립이 아니다** — 진입점에 pydantic 이 필요하다.
#   재복사 전에 이 블록을 읽고 정본에 먼저 반영한다.
# ─────────────────────────────────────────────────────────────────────────
"""03 골든셋 — 문항 명세를 읽어 **골든셋을 조립하고 근거가 실재하는지 검증**한다. 코퍼스 독립이다.

    python 11_golden_build.py --items eval/golden/v2/items.jsonl \
        --parsed data/parsed/databricks --out eval/golden/v2/queries.jsonl

**문항은 코드가 아니라 데이터다.** 질문 문장·정답·판정 기준은 문서를 읽고 나오는 것이라
코드가 만들 수 없다. 이 스크립트는 사람·모델이 쓴 명세를 받아 *근거가 정말 거기 있는지*
확인하고 채점기가 읽을 형태로 조립한다.

근거를 적는 방식이 둘이고, **왜 둘인지가 이 스크립트의 핵심**이다.

  quote   원문 문장을 그대로.        본문 · 각주용
  anchor  문서 · 페이지 · 행 라벨 · 값.  **표용**

표를 왜 문장으로 안 적나 — 표를 평문으로 펴는 방식은 **파서마다 다르다.**
한 파서의 직렬화 문자열을 정답으로 굳히면 파서를 바꾸는 순간 그 문항이 죽는다.
파서 교체는 흔한 처방이므로 계측기가 자기 처방에 죽는다.

  실측(study-rag, 표 span 22개) — 문자열로 잡았을 때 pypdf 생존 6/22(27%).
  앵커로 바꾸면 16/18(89%). 근거는 `15_span_portability.py`.

산문은 파서가 달라도 거의 같게 펴지므로 `quote` 로 충분하다(실측 각주 3/3 이식).

명세 한 줄 —
  {"id":"Q39","type":"temporal","q":"...","answer":"...","judge_criteria":"...",
   "evidence":[{"doc":"2025-11","page":11,"label":"주요 지표","values":["1.8"]},
               {"doc":"2026-02","page":11,"quote":"올해 주요 지표는 …"}]}

⚠️ 근거가 하나라도 코퍼스에서 안 잡히면 **그 문항을 통과시키지 않는다.**
   조용히 넘기면 채점기가 그 문항을 영영 실패로 센다.
"""
from __future__ import annotations
import argparse, collections, json, pathlib, re, sys, unicodedata


from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation.parser_fidelity import (NOT_CHECKED,           # noqa: E402,F401
                                            evaluate_parser_fidelity,
                                            has_value, load_units, norm,
                                            norm_cells, resolve, row_unique,
                                            table_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="문항 명세 → 골든셋 조립·검증")
    ap.add_argument("--items", required=True, type=pathlib.Path)
    ap.add_argument("--parsed", required=True, type=pathlib.Path,
                    help="근거 검증에 쓸 파싱 산출. **정답을 여기서 만들지 않는다** — 확인만 한다")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--review", type=pathlib.Path,
                    help="검토 결과를 문항 단위로 정규화한 JSON "
                         "({문항id: {status, why}}). 주면 그 status 를 쓴다. "
                         "안 주면 전부 draft — 검토받은 것과 안 받은 것을 섞지 않는다")
    ap.add_argument("--max-ambiguity", type=int, default=3,
                    help="앵커 하나가 이보다 많은 조각에 걸리면 경고. 계측기가 헐거워진다")
    a = ap.parse_args()

    items = [json.loads(l) for l in a.items.read_text().splitlines() if l.strip()]
    # 검토 결과가 있으면 문항 status 를 그 판정으로 쓴다.
    #   verified 검토 통과 · revised 지적을 반영해 고침(고친 결과는 재검토 전) · draft 미판정
    review = json.loads(a.review.read_text()) if a.review else {}
    units = load_units(a.parsed)
    if not items or not units:
        sys.exit("✗ 명세나 파싱 산출이 비었다")
    print(f"■ 조립  명세 {len(items)}문항 · 코퍼스 조각 {len(units):,}개  ({a.parsed})")

    # 🔴 **계측기는 하나다** `[09-21]` — 판정은 `rag/evaluation/parser_fidelity.py` 가 하고
    # 이 파일은 **그 결과를 화면에 그리고 골든셋을 조립**한다. Parsing QA 게이트가 같은
    # 함수를 부른다 — 러너를 실행해 stdout 을 파싱하지 않게 하려는 것이다.
    # ▲ `resolve()` 를 여기서 다시 부르지 않는다. 두 번 재면 두 벌이 되고 곧 갈라진다
    report = evaluate_parser_fidelity(items, units, max_ambiguity=a.max_ambiguity)
    by_item = report.by_item()

    out, bad, amb, coll, brk, unchecked = [], [], [], [], [], []
    ans_diff: list[tuple[str, bool, bool]] = []   # 작성자 선언 ↔ 근거 유무가 어긋난 문항
    for it in items:
        # locs 는 **gold_spans 와 1:1** 이어야 한다. 앵커는 자기 doc/page 를 이미 들고 있으므로
        # 같은 배열에 섞으면 짝이 어긋난다 — 실제로 Q46 의 인용문 위치가 다른 호로 찍혔다.
        spans, anchors, locs, docs = [], [], [], set()
        for r in by_item.get(it["id"], []):
            ev = r.evidence
            if not r.ok:
                bad.append((it["id"], r.why, ev))
                continue
            if r.n_hits > a.max_ambiguity:
                amb.append((it["id"], r.n_hits, ev))
            if "label" in ev:
                for v in r.bracketed:
                    brk.append((it["id"], ev["label"], v))
                # 검사 결과를 앵커에 남긴다 — True 유일 / False 충돌 / None 미검사(평문 레인).
                # 감사(15번)가 다시 재지 않고 이 기록을 읽는다. 검사한 쪽이 기록하는 게 맞다
                ev["_row_unique"] = r.row_unique
                if r.row_unique is None:
                    unchecked.append((it["id"], ev["label"]))
                elif r.collides_with:
                    coll.append((it["id"], ev["label"], ev.get("values") or [],
                                 r.collides_with))
            u = r.hits[0]
            docs.add(ev["doc"])
            if "quote" in ev:
                spans.append(ev["quote"])                 # 원문 문장 — 파서 독립
                locs.append(f'{ev["doc"]} p.{ev["page"]} {u.get("type","?")}')
            else:
                anchors.append({"doc": ev["doc"], "page": ev["page"],
                                "label": ev["label"], "values": ev.get("values") or [],
                                "row_unique": ev.get("_row_unique"),
                                "hit_type": u.get("type", "?"),   # 표에 걸렸나 본문에 걸렸나
                                "n_units": r.n_hits})     # 좌표 — 파서 독립
        if "answerable" in it and bool(it["answerable"]) != bool(docs):
            ans_diff.append((it["id"], bool(it["answerable"]), bool(docs)))
        out.append({
            "id": it["id"], "status": review.get(it["id"], {}).get("status", "draft"), "q": it["q"], "type": it["type"],
            # 🔴 **`answerable` 은 근거 유무가 정한다 — 그게 계약이다.**
            # `GoldenCase` 가 *answerable=False ⟺ gold_evidence 없음* 을 강제한다.
            # ▲ **작성자가 쓰는 뜻과 다르다** `[2026-09-21 실측, 한 번 틀리고 정정]` —
            #   작성자: *"이 질문에 답이 있나"* (의미론)
            #   여기  : *"회수할 근거가 있나"* (검색론)
            # *"8월 값은?"* 처럼 **"없다"를 입증할 근거가 있는** 문항은 검색이 **성공해야** 하므로
            # 검색론으로는 `True` 다. 값을 작성자 선언으로 바꾸면 스키마가 그 문항을 **탈락**시킨다.
            # ⇒ 값은 그대로 두고, **어긋나면 말한다**. 앞 판의 문제는 값이 아니라 **조용함**이었다
            "difficulty": it.get("difficulty"), "answerable": bool(docs),
            "gold_docs": sorted(docs), "gold_spans": spans, "gold_anchors": anchors,
            "span_loc": locs, "answer": it.get("answer"), "targets": it.get("targets"),
            "judge_criteria": it.get("judge_criteria"), "source": it.get("source"),
        })

    if ans_diff:
        print(f"\n▲ **`answerable` 이 작성자 선언과 다르다** {len(ans_diff)}건 — "
              f"**값은 근거 유무를 따른다**(계약). 선언은 의미론이고 여기는 검색론이다")
        for cid, declared, used in ans_diff:
            print(f"     [{cid}] 선언 {declared} → 기록 {used}  "
                  f"(근거가 {'있다' if used else '없다'})")
        print("     🔴 뜻이 다르다고 보면 **문항을 고친다** — 근거를 빼거나 선언을 지운다. "
              "조용히 넘어가면 다음 사람이 선언을 사실로 읽는다")

    print(f"\n■ 근거 검증")
    n_ev = report.total          # 🔴 두 곳에서 세지 않는다
    print(f"  해결 {report.resolved}/{n_ev}  (인용 {sum(len(o['gold_spans']) for o in out)}"
          f" · 앵커 {sum(len(o['gold_anchors']) for o in out)})")
    for qid, why, ev in bad:
        print(f"  ✗ {qid}  {why}  ←  {json.dumps(ev, ensure_ascii=False)[:90]}")
    for qid, n, ev in amb:
        print(f"  ▲ {qid}  {n}개 조각에 걸린다 (상한 {a.max_ambiguity}) "
              f"←  {ev.get('label') or ev.get('quote','')[:34]}")
    if amb:
        print("    → 값을 하나 더 묶으면 좁혀진다. 헐거우면 엉뚱한 자리도 정답이 된다")
    for qid, label, v in brk:
        print(f"  ▲ {qid}  값에 괄호가 섞였다: {label} = {v!r}"
              f"  → 파서 표기다. 순수 숫자만 남긴다")
    for qid, label, vals, other in coll:
        print(f"  ▲ {qid}  행이 유일하지 않다: {label} {vals}"
              f"  ←  '{other}' 행도 만족한다")
    if coll:
        print(f"    → **그 행의 다른 값을 더 묶는다.** 실측: 값 1개 유일성 41% · 3개 100%")
    if unchecked:
        print(f"  ○ 행 유일성 **미검사** {len(unchecked)}건 — 이 레인은 표 구조가 없다(평문)")
        print(f"    → 통과가 아니라 **안 잰 것**이다. 구조화 파서 레인에서 따로 확인한다")

    print(f"\n■ 분포")
    print("  유형 " + json.dumps(dict(collections.Counter(o["type"] for o in out)),
                                 ensure_ascii=False))
    dc = collections.Counter(d for o in out for d in o["gold_docs"])
    tot = sum(dc.values()) or 1
    print("  출처 " + " · ".join(f"{d} {n}({n/tot*100:.0f}%)" for d, n in dc.most_common()))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    print(f"\n→ {a.out}  {len(out)}문항")
    if bad:
        print("\n  ✗ 근거를 못 찾은 것이 있다. **고치기 전에 이 골든셋으로 측정하지 않는다**")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
