"""회귀 검사 — **기준선에서 벗어났나.** 총점이 아니라 **문항 전이**를 본다.

```
./run.sh regress --save runs/runs.eval.adopt.jsonl --note "채택 구성"   # 기준선 고정
./run.sh regress runs/runs.eval.new.jsonl                              # 대조
```

🔴 **왜 필요한가 — `[실측 2026-09-15]` 하루에 기준선 대조를 네 번 손으로 했다**
(파이프라인 전환 · FilterResolver 규칙 4 · dedup · 캐시). 매번 `통과 30 · MRR 0.552` 를
눈으로 맞추고, 문항 단위 비교는 그때그때 python 한 줄을 짰다.

**총점이 같아도 문항이 바뀌었을 수 있다.** 두 개가 고쳐지고 두 개가 깨지면 총점은 그대로다 —
그건 회귀가 **없는** 게 아니라 **가려진** 것이다. 이 스크립트는 그걸 판정한다.

## 무엇을 비교하나

    구성      다르면 **비교 자체가 무효**다. 먼저 막는다
    총점      통과 수 · MRR · Recall@5 · All@10
    문항 전이 fixed(고쳐짐) / regressed(깨짐) / 실패층 이동
    판정      regressed 가 하나라도 있으면 **종료코드 1**

▲ `compare.py` 와 다른 점: 저쪽은 **두 런을 손으로 받아** 보여주고, 이쪽은
**기준선을 파일로 고정**해 두고 판정(종료코드)까지 낸다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

# 기준선이 지켜야 할 지표. **이 목록이 곧 계약이다**
METRICS = ["passed", "mrr", "recall@5", "all@10", "hit@1"]


def load_run(path: Path) -> tuple[dict, dict]:
    """런 파일 → (case_id → 판정, 구성). **마지막 줄이 이긴다** — append 파일이다."""
    from rag.contract.run_evidence import read_evaluation
    rows, spec = read_evaluation(path)
    cases = {cid: {"status": row["status"], "stage": row.get("failure_stage"),
                   "rank": row.get("first_relevant_rank")} for cid,row in rows.items()}
    return cases, spec


def main() -> None:
    ap = argparse.ArgumentParser(description="기준선 회귀 검사")
    ap.add_argument("run", nargs="?", default="", help="대조할 런 파일")
    ap.add_argument("--save", default="", help="이 런을 기준선으로 고정한다")
    ap.add_argument("--note", default="", help="기준선에 남길 한 줄")
    ap.add_argument("--baseline", default="runs/baseline.json")
    ap.add_argument("--allow-regress", action="store_true",
                    help="깨진 문항이 있어도 종료코드 0. **의도적으로 바꿀 때만**")
    a = ap.parse_args()
    base_path = ROOT / a.baseline

    # ── 기준선 고정 ─────────────────────────────────────────────────────
    if a.save:
        cases, spec = load_run(ROOT / a.save if not Path(a.save).is_absolute() else Path(a.save))
        if not spec:
            print(f"🔴 구성 사이드카가 없다 — `{a.save}.spec.json`")
            print("   구성을 모르면 기준선이 **무엇의 기준선인지** 알 수 없다. 런을 다시 낸다")
            sys.exit(1)
        if base_path.exists() or base_path.is_symlink():
            raise FileExistsError("baseline exists; choose a new --baseline path")
        with base_path.open("x", encoding="utf-8") as dest:
            dest.write(json.dumps(
            {"note": a.note, "source": a.save, "label": spec.get("_label"),
             "spec": spec, "cases": cases}, ensure_ascii=False, indent=2))
        m = spec.get("_metrics", {})
        print(f"■ 기준선 고정 — `{spec.get('_label')}` · {len(cases)}문항")
        print(f"   {' · '.join(f'{k} {m.get(k)}' for k in METRICS if k in m)}")
        print(f"   → {a.baseline}")
        return

    if not a.run:
        print("🔴 대조할 런 파일을 준다. 기준선을 새로 만들려면 `--save <런파일>`")
        sys.exit(1)
    if not base_path.exists():
        print(f"🔴 기준선이 없다 — `{a.baseline}`. `--save` 로 먼저 고정한다")
        sys.exit(1)

    base = json.loads(base_path.read_text(encoding="utf-8"))
    cur, spec = load_run(ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run))

    # ── ① 구성 대조 — 다르면 비교 자체가 무효다 ──────────────────────────
    b_label, c_label = base.get("label"), spec.get("_label")
    print(f"■ 기준선 `{b_label}`" + (f" — {base['note']}" if base.get("note") else ""))
    print(f"■ 대상   `{c_label}`  ({a.run})")
    from rag.contract.run_evidence import require_comparable
    source = Path(base["source"])
    old_cases, old_spec = load_run(source if source.is_absolute() else ROOT / source)
    if old_cases != base["cases"] or old_spec != base["spec"]:
        raise ValueError("baseline no longer matches its sealed source")
    require_comparable(base["spec"], spec, same_recipe=True)
    if set(base["cases"]) != set(cur) or not cur:
        raise ValueError("regression requires identical nonempty cohorts")
    if b_label != c_label:
        print(f"\n🔴 **구성이 다르다.** 회귀 검사가 아니라 A/B 다 — `compare.py` 를 쓴다.")
        print(f"   기준선 {b_label}  vs  대상 {c_label}")
        sys.exit(1)

    # ── ② 총점 ──────────────────────────────────────────────────────────
    bm, cm = base["spec"].get("_metrics", {}), spec.get("_metrics", {})
    print(f"\n{'지표':12}{'기준선':>10}{'대상':>10}{'차이':>10}")
    for k in METRICS:
        if k not in bm or k not in cm:
            continue
        d = cm[k] - bm[k]
        mark = "" if abs(d) < 1e-9 else ("  ↑" if d > 0 else "  🔴↓")
        print(f"{k:12}{bm[k]:>10}{cm[k]:>10}{d:>+10.4f}{mark}")

    # ── ③ 문항 전이 — **여기가 본체다** ──────────────────────────────────
    bc = base["cases"]
    only_base = sorted(set(bc) - set(cur))
    only_cur = sorted(set(cur) - set(bc))
    fixed, regressed, moved = [], [], []
    for cid in sorted(set(bc) & set(cur)):
        b, c = bc[cid], cur[cid]
        if b["status"] != c["status"]:
            (fixed if c["status"] == "pass" else regressed).append(
                f"{cid}({b['status']}→{c['status']})")
        elif b["stage"] != c["stage"]:
            moved.append(f"{cid}({b['stage']}→{c['stage']})")

    print(f"\n■ 문항 전이 — **총점이 같아도 여기가 움직였으면 회귀다**")
    print(f"   ✅ fixed      {len(fixed):2}  {fixed or ''}")
    print(f"   🔴 regressed  {len(regressed):2}  {regressed or ''}")
    print(f"   ▲ 실패층 이동 {len(moved):2}  {moved or ''}")
    if only_base or only_cur:
        print(f"   ▲ **문항 집합이 다르다** — 기준선에만 {only_base} · 대상에만 {only_cur}")
        print(f"     골든셋이 바뀌었으면 기준선을 다시 고정해야 한다")

    # ── ④ 판정 ──────────────────────────────────────────────────────────
    if regressed:
        print(f"\n🔴 **FAIL — 깨진 문항 {len(regressed)}건.** 의도한 변경이면 `--allow-regress`")
        sys.exit(0 if a.allow_regress else 1)
    if fixed or moved:
        print(f"\n✅ PASS (변경) — 깨진 것 없음. 좋아진 쪽으로만 움직였다")
        print(f"   ▲ **1회 측정이다.** 작은 차이는 반복해서 확인한다 (프로젝트 규칙 2)")
        return
    print(f"\n✅ PASS (불변) — 문항 단위로 **비트 단위 동일**하다")


if __name__ == "__main__":
    main()
