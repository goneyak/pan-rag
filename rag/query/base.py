"""층 4-a — **질의 전처리**. 검색 앞에 선다.

    질의 텍스트 → {축: [값]}  +  왜 그렇게 읽었나

**검색기와 가르는 이유**: 검색기는 "무엇이 비슷한가" 를 안다. 질의가 *"어느 범위에서"* 를
말하고 있는지는 **코퍼스 어휘**의 문제고, 그건 검색기가 알 일이 아니다.

🔴 **필터는 검색보다 위험하다.** 리랭커가 틀리면 후보 안에서 순서만 흔들리지만,
필터가 틀리면 **정답이 후보에서 사라진다.** 비대칭이 설계를 정한다:

    맞으면   후보가 줄어 순위가 올라간다        (이득)
    틀리면   정답이 아예 없어진다              (치명적)

⇒ **확신할 때만 `hard`, 애매하면 `soft`, 단서 없으면 안 건다.** 세 모드를 다 만든다.
`[실측 2026-09-15]` 이 코퍼스 38문항: 확신 18 · 애매 5 · 단서없음 15.
"""
from __future__ import annotations

from typing import Any

from rag.schema.document import StrictModel


class ResolvedFilter(StrictModel):
    """한 축을 어떻게 읽었나. **판정만 담지 않고 근거와 버린 것을 같이 담는다.**

    `rejected` 가 이 모델의 존재 이유다 — 판본을 잘못 골라 생긴 오답(G-15)은
    *무엇을 버렸는지* 를 봐야 원인을 짚을 수 있다.
    """

    axis: str                                  # 축 이름. 예: "edition"
    field: str                                 # Chunk 의 어느 필드에 걸까
    mode: str                                  # "hard" | "soft"
    values: list[str]                          # 이 축에서 허용할 값
    resolved_by: list[str]                     # 어느 규칙이 잡았나 — 규칙별 정확도를 나중에 잰다
    rejected: list[str]                        # 버린 후보값. **비어 있으면 안 걸린 것과 같다**
    note: str | None = None


class FilterPlan(StrictModel):
    """질의 하나에 대한 전체 계획. 축이 없으면 **빈 계획**이고 그건 정상이다."""

    query: str
    filters: list[ResolvedFilter] = []

    def as_dict(self) -> dict[str, Any]:
        """`RetrievalResult.resolved_filters` 에 그대로 들어갈 형태."""
        return {f.axis: {"values": f.values, "mode": f.mode,
                         "resolved_by": f.resolved_by, "candidates_rejected": f.rejected,
                         **({"note": f.note} if f.note else {})}
                for f in self.filters}
