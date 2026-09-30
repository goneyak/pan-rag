"""정제 부품의 계약. **v1 은 `Chunk[] → Chunk[]` 만 둔다** (D-020 ②).

`RefinedChunk` 라는 새 영속 스키마를 만들지 않는 이유 — 정제의 성격이 균일하지 않다.
overlap 은 `content` 를, balanced split 은 **경계 자체**를, header repetition 은
`content` 만 바꾼다. 지금 스키마를 나누면 **무엇이 달라지는지 모르는 채 자리부터 만드는 것**이다.
단계를 먼저 가르고, 스키마는 필요가 드러나면 그때 나눈다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from rag.chunkers.base import ExecutionClass
from rag.schema.chunk import Chunk, RefinementRef, config_hash


class RefinerBase(ABC):
    """정제 부품 하나. `registry.register("refiner", <이름>)` 로 등록한다.

    **캐시 키에 들어가는 것이 셋이다** (D-014 ② 의 형태를 그대로 쓴다):

        refinement cache key = chunk artifact + refiner_id + version + config

    그래서 `version` 이 클래스 속성으로 있다 — **로직을 고치면 반드시 올린다.**
    안 올리면 바뀐 코드가 옛 캐시에 히트해서 실험 비교가 조용히 무효가 된다.
    """

    #: 이 정제의 이름. `Chunk.metadata["refiners"]` 에 남는다
    refiner_id: str

    #: 로직 판. **고치면 올린다** — 안 올리면 캐시가 옛 결과를 준다
    version: str = "1"

    #: 무엇을 호출하나. 정제는 대개 순수 계산이지만 LLM 정제도 있을 수 있다
    execution_class: ExecutionClass = ExecutionClass.DETERMINISTIC

    #: 🔴 **문서 안 순서에 의존하나.** True 면 `_require_order()` 가 실행 전에 막는다.
    #: 순서가 안 잡힌 입력에 순서 의존 정제를 돌리면 **엉뚱한 청크에 붙는다 — 조용히**
    requires_order: bool = False

    #: 🔴 **원문을 보존해야 하나.** True 면 `content_raw` 가 없는 청크가 오면 터진다.
    #: `content_raw or content` 로 폴백하면 **이미 붙은 보강·겹침이 다음 청크로 전파된다**
    requires_content_raw: bool = False

    @abstractmethod
    def refine(self, chunks: list[Chunk], config: dict[str, Any]) -> list[Chunk]:
        """청크 목록을 받아 조정된 목록을 돌려준다.

        **입력 목록의 순서가 의미를 갖는다** — overlap 은 앞 청크를 봐야 한다.
        청커가 읽기 순서를 보존하는 것이 여기서 값을 한다.
        """

    # ── 실행 전 관문 ────────────────────────────────────────────────────
    def _require_order(self, chunks: list[Chunk]) -> None:
        """`document_order` 가 실제로 부여됐는지 확인한다. 아니면 **터뜨린다** (D-022 ①).

        **문서 경고로는 못 막는다.** `assign_document_order()` 를 안 부르면
        전부 0 이고, 그 입력에 `adjacent_merge` 를 돌리면 파편이 엉뚱한 청크에 붙는다.
        조용히 틀리는 것이 이 프로젝트가 계속 막으려는 실패 방식이다 —
        **사후 점검이 아니라 실행 전에 막는다.**

        문서별로 본다 — 여러 문서의 청크가 한 목록에 섞여 올 수 있다.
        """
        if not self.requires_order or len(chunks) < 2:
            return
        by_doc: dict[str, list[int]] = {}
        for c in chunks:
            by_doc.setdefault(c.document_id, []).append(c.document_order)
        for doc, orders in by_doc.items():
            if len(orders) < 2:
                continue
            if len(set(orders)) == 1:
                raise ValueError(
                    f"{self.refiner_id}: document_order must be assigned before "
                    f"order-dependent refinement — {doc} 의 청크 {len(orders)}개가 "
                    f"전부 {orders[0]} 이다. `assign_document_order()` 를 먼저 부른다")
            if len(set(orders)) != len(orders):
                dup = sorted({o for o in orders if orders.count(o) > 1})
                raise ValueError(
                    f"{self.refiner_id}: document_order must be assigned before "
                    f"order-dependent refinement — {doc} 에 중복 order {dup} 가 있다 "
                    f"(순서가 비결정적이면 결과도 비결정적이다)")
            # 🔴 **부여됐다고 정렬된 게 아니다.** 로직은 리스트 순서에 의존하는데
            # 관문이 uniqueness 만 보면 반쪽이다 — 실증: order [2,1,0] 을 주면
            # 파편이 order 상 다음이 아니라 **리스트상 다음**에 붙었다
            if orders != sorted(orders):
                raise ValueError(
                    f"{self.refiner_id}: input must be sorted by document_order "
                    f"before order-dependent refinement — {doc} 의 순서가 "
                    f"{orders[:6]}{'...' if len(orders) > 6 else ''} 이다. "
                    f"**여기서 정렬하지 않는다** — upstream 이 순서를 깬 버그를 숨기게 된다")

    def _require_content_raw(self, chunks: list[Chunk]) -> None:
        """원문 보존이 필요한 정제에 `content_raw` 없는 청크가 오면 **터뜨린다.**

        **폴백을 남기지 않는 것이 요점이다.** `content_raw or content` 로 물러서면
        이미 붙은 breadcrumb·겹침이 다음 청크로 **전파되고 조용히 틀린다.**
        계약이 "raw 필요" 라면 코드도 그 계약을 믿고 써야 한다 —
        관문을 두고 폴백도 남기면 관문을 빼먹었을 때 또 지나간다.
        """
        if not self.requires_content_raw:
            return
        missing = [c.chunk_id for c in chunks if c.content_raw is None]
        if missing:
            raise ValueError(
                f"{self.refiner_id}: content_raw is required for source-preserving "
                f"refinement — missing: {missing[:5]}"
                f"{f' 외 {len(missing) - 5}개' if len(missing) > 5 else ''}")

    # ── 하위 정제가 같이 쓰는 것 ────────────────────────────────────────
    @staticmethod
    def _rebuild(chunk: Chunk, **changes: Any) -> Chunk:
        """필드를 바꾼 새 `Chunk` 를 **검증을 거쳐** 만든다.

        🔴 `model_copy(update=...)` 를 쓰지 않는다 — validator 를 건너뛰어서
        `char_count` 가 본문과 어긋난 채로 통과한다. 그러면 청크 길이 통계가 전부 거짓이 된다.
        """
        data = chunk.model_dump()
        data.update(changes)
        return Chunk.model_validate(data)

    def _history(self, chunk: Chunk, config: dict[str, Any],
                 **details: Any) -> list[RefinementRef]:
        """이 정제가 무엇을 했는지 `refinement_history` 에 쌓는다 (D-022 ⑤).

        **`metadata` 가 아니라 first-class 다** — 재현성에 필요한 정보가
        자유 dict 에 묻혀 있으면 안 된다. 목록인 이유는 정제가 연쇄될 수 있고
        **무엇이 어떤 순서로 돌았는지**가 결과 해석에 필요하기 때문이다.
        """
        return [*chunk.refinement_history,
                RefinementRef(refiner_id=self.refiner_id, version=self.version,
                              config_hash=config_hash(config), details=details)]
