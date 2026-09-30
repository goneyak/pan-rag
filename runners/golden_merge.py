#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/17_golden_merge.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""03 골든셋 — 여러 판본을 **하나로 합치고 스키마 차이를 드러낸다.** 코퍼스 독립이다.

    python 17_golden_merge.py --out eval/golden/v2/queries.merged.jsonl \
        eval/golden/v1/queries.jsonl eval/golden/v2/queries.jsonl

**합치는 것은 동결이 아니다.** 이 파일은 감사·비교용이고, 동결은 dev/test 분할 뒤에 따로 한다.

왜 스키마 차이를 굳이 찍나 — 판본마다 근거 표기 방식이 다를 수 있다.
이 프로젝트가 그 예다: v1 은 **문자열 span**(파서에 묶임), v2 는 **앵커**(파서 독립).
합치면 한 평가셋 안에 두 방식이 공존하고, **파서를 바꾸면 한쪽만 죽는다.**
그 사실이 합계 숫자에 묻히면 다음 세션이 "이 평가셋은 파서 독립"이라고 잘못 읽는다.
"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys


def load(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def normalize(it: dict, src: str) -> dict:
    """없는 필드를 채운다 — 채점기가 `.get()` 없이 읽는 자리가 있다."""
    it.setdefault("gold_spans", [])
    it.setdefault("gold_anchors", [])
    it.setdefault("span_loc", [])
    it.setdefault("answerable", bool(it.get("gold_docs")))
    it["_src"] = src
    return it


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 판본 병합 · 스키마 차이 보고")
    ap.add_argument("inputs", nargs="+", type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()

    merged, seen = [], {}
    for p in a.inputs:
        src = p.parent.name
        for it in load(p):
            qid = it.get("id")
            if qid in seen:
                sys.exit(f"✗ id 충돌: {qid} — {seen[qid]} 와 {src}. 합치기 전에 갈라야 한다")
            seen[qid] = src
            merged.append(normalize(it, src))

    print(f"■ 병합  {len(merged)}문항  ←  " + " + ".join(f"{p.parent.name}({len(load(p))})"
                                                        for p in a.inputs))

    # ── 근거 표기 방식 — 여기가 이 스크립트의 존재 이유다 ────────────────
    print("\n■ 근거 표기 방식 — 판본마다 다르면 파서 교체 때 한쪽만 죽는다\n")
    print(f"{'출처':10}{'문항':>6}{'문자열 span':>14}{'앵커':>8}{'앵커 보유 문항':>16}")
    print("-" * 56)
    by = collections.defaultdict(lambda: [0, 0, 0, 0])
    for it in merged:
        b = by[it["_src"]]
        b[0] += 1
        b[1] += len(it["gold_spans"])
        b[2] += len(it["gold_anchors"])
        b[3] += bool(it["gold_anchors"])
    for src, b in by.items():
        print(f"{src:10}{b[0]:>6}{b[1]:>14}{b[2]:>8}{b[3]:>16}")
    print("-" * 56)
    tot_a = sum(b[3] for b in by.values())
    print(f"{'계':10}{len(merged):>6}{sum(b[1] for b in by.values()):>14}"
          f"{sum(b[2] for b in by.values()):>8}{tot_a:>16}")
    share = tot_a / max(1, len(merged)) * 100
    print(f"\n  앵커를 쓰는 문항 {tot_a}/{len(merged)} ({share:.0f}%)")
    if share < 100:
        print(f"  ▲ 나머지 {len(merged)-tot_a}문항({100-share:.0f}%)은 **문자열 span** 이다 — "
              f"파서를 바꾸면 그쪽이 죽는다")
        print(f"    → 결론에 '이 평가셋은 파서 독립' 이라고 적지 않는다. 조건을 같이 적는다")

    # ── 유형·출처 분포 ──────────────────────────────────────────────────
    print("\n■ 분포")
    tc = collections.Counter(it.get("type") for it in merged)
    print("  유형 " + " · ".join(f"{k} {v}" for k, v in tc.most_common()))
    dc = collections.Counter(d for it in merged for d in (it.get("gold_docs") or []))
    tot = sum(dc.values()) or 1
    print("  출처 " + " · ".join(f"{d} {n}({n/tot*100:.0f}%)" for d, n in dc.most_common()))
    na = [it["id"] for it in merged if not it.get("gold_docs")]
    print(f"  Level 1 분모 {len(merged)-len(na)} · 제외 {len(na)} {na}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(json.dumps(it, ensure_ascii=False) for it in merged) + "\n")
    print(f"\n→ {a.out}  **감사·비교용이다. 동결이 아니다** — 동결은 dev/test 분할 뒤에")
    return 0


if __name__ == "__main__":
    sys.exit(main())
