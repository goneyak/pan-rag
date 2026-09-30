"""층 7 — `EvaluationResult`. **자리만 둔다. 지금 채우지 않는다.**

평가셋이 없다 (PLAN §7: Phase 3 전 평가셋 안 만든다). 지표를 지금 고정하면
상상으로 짓는 것이고, 상상으로 지은 스키마는 실제 평가셋을 만들 때 반드시 갈린다.

Phase 4 착수 때 확정한다. 그때 채울 후보:
    retrieval  — Recall@k · MRR · nDCG · Hit Rate
    generation — 충실도(faithfulness) · 인용 정확도 · null 질의 기각률
    ⚠️ 30문항의 95% CI 가 ±0.246 이다 (PLAN §3 Phase 4). 작은 차이는 "비긴" 게
       아니라 **모른다** 는 뜻이고, 그때는 고르지 않는다.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from rag.schema.document import StrictModel


class EvaluationResult(StrictModel):
    """(미확정) — 필드는 Phase 4 에서 확정한다.

    지금 이 클래스의 용도는 하나다: **파이프라인이 이 자리를 비워두고 있음을 명시**하는 것.
    자리가 없으면 다음 세션이 "평가는 다 됐나" 를 코드에서 알 수 없다.
    """

    experiment_id: str
    run_id: str | None = None
    golden_set_id: str | None = None       # None = 평가셋이 아직 없다
    metrics: dict[str, Any] = Field(default_factory=dict)
    note: str = "(미확정) — 지표 정의는 Phase 4 에서 확정한다"
