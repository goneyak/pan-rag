"""리랭커의 계약 — **후보를 다시 세운다. 후보를 만들지는 않는다.**

검색기와 가르는 이유:

    Retriever  질의 → 후보 N개        (색인 전체를 훑는다. 싸야 한다)
    Reranker   질의 × 후보 N개 → 순위  (한 쌍씩 함께 읽는다. 비싸다)

**리랭커는 색인에 없는 것을 데려올 수 없다.** 그래서 `candidate_k` 가 이 층의 상한이고,
후보 누락은 리랭커로 고쳐지지 않는다 — `[실측 2026-09-15]` hybrid regression 4건이
전부 *후보 안에 있으면서 순위만 밀린* 경우여서 이 층이 처방이 된 것이다.
누락이었다면 검색기를 고쳐야 했다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class RerankerError(RuntimeError):
    """리랭커를 쓸 수 없다. **조용히 원본 순서를 돌려주지 않는다** —
    그러면 "리랭커를 켰는데 결과가 같다" 가 되고, 껐는지 안 들었는지 구별할 수 없다."""


class RerankerBase(ABC):
    reranker_id: str
    version: str = "1"

    @abstractmethod
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """질의와 각 문서의 관련도. **높을수록 관련**. 입력 순서와 같은 길이로 돌려준다."""

    @classmethod
    def capability(cls) -> dict[str, Any]:
        """쓸 수 있나. 못 쓰면 **사유를 돌려준다** — 무거운 의존성은 없을 수 있다."""
        return {"available": True, "reason": None}
