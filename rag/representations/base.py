"""축 ③⑥ — 표현과 색인 적격성의 계약 (RUNBOOK §3).

**두 부품이 한 파일에 있는 이유** — 나란히 읽혀야 한다. `enricher` 가 *무엇을 만드나*,
`eligibility` 가 *그중 무엇을 색인하나*. 🔴 **둘을 한 부품으로 합치지 않는다**:
만드는 것은 비싸고(때로 LLM), 고르는 것은 싸고 자주 바뀐다 — 캐시 수명이 다르다.

🔴 **원본을 고치지 않는다.** 두 부품 다 `Chunk` 를 반환하지 않는다 —
sidecar(`schema/representation.py`)만 낸다. 청크를 건드리면 `content_raw_hash` 가 바뀌어
임베딩 캐시·dedup·회귀 비교가 전부 무효가 된다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from rag.chunkers.base import ExecutionClass
from rag.schema.chunk import Chunk
from rag.schema.element import NormalizedElement
from rag.schema.representation import (ChunkEligibility, ChunkRepresentation,
                                       EligibilityOutcome)


class EnricherBase(ABC):
    """청크에 **검색용 표현**을 붙인다. `registry.register("enricher", <이름>)`.

    `elements` 를 같이 받는 이유 — 청크는 `description` 을 안 들고 있다.
    들게 하면 생성문이 청크 본문 옆에 앉아 **원문인 척하기 쉬워진다** (D-015 가 막은 것).
    그래서 **필요할 때 원본에서 가져오고, 만든 것은 sidecar 로 낸다.**
    """

    enricher_id: str
    version: str = "1"
    execution_class: ExecutionClass = ExecutionClass.DETERMINISTIC

    @abstractmethod
    def enrich(self, chunks: list[Chunk],
               elements: dict[str, NormalizedElement],
               config: dict[str, Any]) -> list[ChunkRepresentation]:
        """표현 목록을 만든다. **청크 수와 같을 필요가 없다** — 0개일 수도, 여럿일 수도 있다."""


class EligibilityBase(ABC):
    """무엇을 색인할지 가른다. `registry.register("eligibility", <이름>)`.

    🔴 **본문과 표현을 같이 판정한다.** 둘을 나눠 부르면 *"본문은 못 쓰지만 설명은 쓴다"*
    같은 판단을 표현할 수 없고, 그게 도표 청크에서 정확히 필요한 판단이다.
    """

    eligibility_id: str
    version: str = "1"

    @abstractmethod
    def judge(self, chunks: list[Chunk],
              representations: list[ChunkRepresentation],
              config: dict[str, Any]) -> list[ChunkEligibility]:
        """청크 본문(`representation_id=None`)과 표현 각각에 대해 판정을 낸다.

        🔴 **판정을 빠뜨리지 않는다** — 목록에 없는 것은 "적격" 도 "부적격" 도 아니라
        **안 쟀다**는 뜻이 되고, 하류가 그걸 조용히 적격으로 읽는다.
        """

    # ── 하위 구현이 같이 쓰는 것 ────────────────────────────────────────
    def _verdict(self, chunk_id: str, rep_id: str | None,
                 outcome: EligibilityOutcome, reason: str) -> ChunkEligibility:
        return ChunkEligibility(
            chunk_id=chunk_id, representation_id=rep_id,
            outcome=outcome, reason=reason,
            eligibility_id=self.eligibility_id, eligibility_version=self.version)
