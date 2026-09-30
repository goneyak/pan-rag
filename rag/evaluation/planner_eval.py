"""P0-8 — planner 평가 세트. **검색 골든과 다른 과제다** (P-067 ⑥).

검색 골든은 *"정답 근거를 찾았나"* 를 잰다. 이건 *"이 질문을 지금 capability 로 실행해도 되나"* 를 잰다.
섞으면 한쪽 지표가 다른 쪽 문항에 오염된다.

- 양성(`UNSUPPORTED`) — 정답을 정하려면 **corpus 전체 집합**이 필요한 질문(전체 X 별 건수·합계·전체 순위·top-N)
- 음성(`RETRIEVE`)    — 특히 **hard negative**: 문장은 집계·전수처럼 보이지만 한 표·한 목록 안에서 풀리는 질문

🔴 **지표는 accuracy 가 아니다.** Positive = UNSUPPORTED 일 때 FN(못 푸는 질문을 top-k 로 흘림)이 FP(풀 수 있는데 막음)보다
무겁다 — FN 은 top-k 일부로 **전체에 대한 답을 확신 있게** 말한다. 그래서 둘 다 FN 을 벌하는 두 수를 따로 본다:
`unsupported_recall = TP/(TP+FN)` · `retrieve_precision = TN/(TN+FN)`. 분모가 0 이면 **None — 0 이 아니다**(안 쟀다).

`status="draft"` 문항은 **채점하지 않는다** — 사람이 확정하지 않은 라벨로 규칙을 검증하면 정답이 시스템 자신에게서 나온다.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag.query.planner import CapabilityPlanner, PlanMode
from rag.schema.document import StrictModel


class PlannerCase(StrictModel):
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_mode: PlanMode
    reason: str = Field(min_length=1)          # 왜 그 mode 인가 — 사람이 쓴 판정 근거
    status: Literal["draft", "approved"] = "draft"
    note: str | None = None


def load_cases(path: Path) -> list[PlannerCase]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [PlannerCase(**r) for r in rows]


def score(cases: list[PlannerCase], planner: CapabilityPlanner) -> dict:
    """approved 문항만 채점한다. draft 수는 따로 센다 — "안 쟀다" 와 "재서 통과" 를 가르기 위해서다."""
    graded = [c for c in cases if c.status == "approved"]
    tp = fn = fp = tn = 0
    errors: list[dict] = []
    for c in graded:
        got = planner.plan(c.query).mode
        pos, said_pos = c.expected_mode is PlanMode.UNSUPPORTED, got is PlanMode.UNSUPPORTED
        if pos and said_pos:
            tp += 1
        elif pos:
            fn += 1
            errors.append({"id": c.id, "kind": "FN", "expected": "UNSUPPORTED", "got": "RETRIEVE"})
        elif said_pos:
            fp += 1
            errors.append({"id": c.id, "kind": "FP", "expected": "RETRIEVE", "got": "UNSUPPORTED"})
        else:
            tn += 1
    return {
        "graded": len(graded), "draft_skipped": len(cases) - len(graded),
        "confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "unsupported_recall": tp / (tp + fn) if tp + fn else None,
        "retrieve_precision": tn / (tn + fn) if tn + fn else None,
        "errors": errors,
    }


__all__ = ["PlannerCase", "load_cases", "score"]
