"""P0-8b — planner 평가. **검색 골든과 다른 과제다** — "이 질문을 지금 capability 로 실행해도 되나".

    ./run.sh planner-eval                       # 규칙 0 baseline (양성이 있으면 recall 0 이 정상 — 정책 효과의 기준선)
    ./run.sh planner-eval --rules corpus/planner-rules.yaml

🔴 채점은 `status=approved` 문항만 — 사람이 확정한 라벨로만 규칙을 검증한다. draft 문항은 **관찰**(예측 mode·걸린 draft 규칙)만 찍는다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402
from rag.evaluation.planner_eval import load_cases, score          # noqa: E402
from rag.query.planner import CapabilityPlanner                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="capability planner 평가")
    ap.add_argument("--cases", default="corpus/planner-eval.jsonl")
    ap.add_argument("--rules", default=None, help="capability_rules YAML. 없으면 규칙 0 baseline")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    cases = load_cases(ROOT / a.cases)
    planner = CapabilityPlanner.load(ROOT / a.rules) if a.rules else CapabilityPlanner([])
    res = score(cases, planner)
    active = sum(1 for r in planner.rules if r.status == "active")
    obs = [{"id": c.id, "status": c.status, "expected": c.expected_mode.value,
            "predicted": (p := planner.plan(c.query)).mode.value, "decided_by": p.decided_by,
            "draft_matches": p.draft_matches} for c in cases]
    if a.json:
        print(json.dumps({"rules": len(planner.rules), "active": active, **res, "observation": obs},
                         ensure_ascii=False, indent=1))
        return 0
    print(f"■ planner 평가 — {a.cases} · 규칙 {len(planner.rules)}(active {active})\n")
    print(f"  채점(approved) {res['graded']}건 · draft 건너뜀 {res['draft_skipped']}건")
    print(f"  혼동 {res['confusion']}")
    ur, rp = res["unsupported_recall"], res["retrieve_precision"]
    print(f"  UNSUPPORTED recall  {ur if ur is None else f'{ur:.2f}'}   ← 못 푸는 질문을 얼마나 안 놓치나 (FN 이 무겁다)")
    print(f"  RETRIEVE precision  {rp if rp is None else f'{rp:.2f}'}   ← 통과시킨 것 중 실제 처리 가능한 비율")
    if res["graded"] == 0:
        print("  ? **잰 게 없다 — 통과가 아니다.** approved 문항이 0 이다. 사람이 라벨을 확정해야 채점한다")
    print(f"\n  관찰(채점 아님) — {'id':8} {'status':9} {'expected':12} {'predicted':12} decided_by / draft_matches")
    for o in obs:
        print(f"    {o['id']:8} {o['status']:9} {o['expected']:12} {o['predicted']:12} {o['decided_by']} {o['draft_matches'] or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
