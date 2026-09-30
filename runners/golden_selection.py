"""CLI ↔ `GoldenSelectionSpec` 어댑터. **러너는 전달만 하고 결정하지 않는다.**

🔴 **`rag/` 가 argparse 를 몰라야 해서 여기 있다.** 계약은 `rag/evaluation/selection.py`,
이 파일은 그 계약을 **명령줄에서 받는 통로**일 뿐이다.

🔴 **기본값을 두지 않는다 — `required=True` 다.** `[09-21 실측]` 기본값이 있으면
*"안 줬다"* 와 *"이걸 주기로 했다"* 가 구분되지 않는다. 실제로 그 구분이 없어서
앞 코퍼스 파일을 조용히 읽고 **대상 0건**이 됐다. 이 프로젝트의 규율대로
**모르면 통과가 아니라 실패**다.

▲ **side effect 가 없다.** import 해도 아무 일도 일어나지 않는다 (audit C1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rag.evaluation import GoldenSelectionSpec
from rag.schema.case import CaseStatus


def add_golden_selection_args(ap: argparse.ArgumentParser) -> None:
    """평가 모집단 인자를 붙인다. **이름을 러너마다 다르게 쓰지 않기 위해서다.**"""
    ap.add_argument("--golden", required=True,
                    help="골든셋 JSONL 경로. **기본값 없다** — 어느 판을 평가하는지 매번 밝힌다")
    ap.add_argument("--min-status", required=True,
                    choices=[s.value for s in CaseStatus],
                    help="이 성숙도 이상만 평가한다. **기본값 없다**")


def golden_selection_from_args(a: argparse.Namespace) -> GoldenSelectionSpec:
    """인자를 계약으로. **문자열 → Enum 변환이 여기 한 곳에만 있다.**"""
    return GoldenSelectionSpec(path=Path(a.golden), min_status=CaseStatus(a.min_status))
