"""**어떤 문항을 평가할지**를 한 곳에서 표현한다 (C2).

🔴 **왜 생겼나 — `[09-21 audit]`.** `load_golden` 을 부르는 러너가 일곱인데, 그중 여섯이
골든셋 경로와 `min_status` 를 **각자** 정하고 있었다. 셋은 **앞 코퍼스 파일명이 박혀 있어**
새 코퍼스에서 0건이 됐고, 그 사실이 *"통과 0건"* 이 아니라 *"대상 0건"* 으로 조용히 지나갔다.

**이 모듈이 모집단을 정하지 않는다.** 정하는 것은 바깥(CLI·실험 설정)이고,
여기는 **그 선택을 무엇이라 부르고 어떻게 읽는지**만 갖는다. 그 구분이 요점이다 —
여기에 기본값을 넣으면 여섯 군데 흩어져 있던 조용한 기본값을 **한 군데로 옮겼을 뿐**이 된다.

🔴 **그래서 기본값이 없다.** `GoldenSelectionSpec` 은 두 값을 **반드시** 받는다.

▲ **`split` 은 아직 축이 아니다.** `load_golden` 의 기본값이 `dev` 라 여섯 러너가 전부
**이름도 안 부르고 dev 만** 보고 있었다. 그 암묵을 없애려고 아래에서 **명시로 넘긴다** —
값은 그대로고 *보이게* 됐다. 두 번째 값이 필요해지는 순간 축으로 올린다 (그때까지는 추정 설계다).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.evaluation.loader import LoadResult, load_golden
from rag.schema.case import CaseSplit, CaseStatus


@dataclass(frozen=True)
class GoldenSelectionSpec:
    """평가 모집단의 선택. **값은 바깥이 정하고 여기는 이름만 갖는다.**"""

    path: Path
    min_status: CaseStatus

    def __post_init__(self) -> None:
        # 🔴 문자열을 조용히 받아주지 않는다 — 받아주면 러너마다 파싱 방식이 갈린다
        if not isinstance(self.min_status, CaseStatus):
            raise TypeError(f"min_status 는 CaseStatus 다 — {type(self.min_status).__name__}")
        object.__setattr__(self, "path", Path(self.path))

    def label(self) -> str:
        """런 기록에 싣는 표시. **무엇을 평가했는지가 결과 안에 있어야 한다.**"""
        return f"{self.path.name}@{self.min_status.value}"


def load_selected_golden(spec: GoldenSelectionSpec, **extra) -> LoadResult:
    """선택을 읽는다. **일곱 러너가 전부 이 문을 지난다.**

    `extra` 는 `load_golden` 의 나머지 축(`unlock_heldout` 등)을 그대로 통과시킨다 —
    아직 공통 축이 아닌 것을 계약에 올리지 않기 위해서다.
    """
    # ▲ `split` 을 **명시로** 넘긴다 — 위 머리말의 이유. 값은 기존과 같다
    extra.setdefault("split", CaseSplit.DEV)
    return load_golden(spec.path, min_status=spec.min_status, **extra)
