"""중복 제거를 **검색기 층으로** 올린다 — 순서가 선언과 일치해야 하기 때문이다.

🔴 **왜 옮겼나 — `[리뷰 지적 2026-09-15]`.**
`PipelineSpec.stage_order()` 는 `soft필터 → dedup → 분해 → MMR` 이라고 선언하는데,
실제 실행은 `soft필터 → 분해 → MMR → dedup` 이었다. 분해·MMR 은 검색기 데코레이터라
`wiring` 이 체인으로 감쌌고, dedup 만 `QueryPipeline.run()` 안에 있었기 때문이다.

**지금 코퍼스에서는 증상이 안 나타났다** — 완전 동일 청크가 1%뿐이라 `dedup` A/B 가
비트 단위로 같았다. 그러나 **순서가 뒤집힌 방향이 나쁘다**:

    선언:  dedup → 분해     중복을 먼저 지우고 축 값별 통을 채운다
    실제:  분해 → dedup     통을 채운 뒤 지운다 → **축 다양성을 깎을 수 있다**

D-034 와 같은 함정이다 — MMR 이 판본 간 유사 청크를 깎아 `temporal_trend` 에 역효과를 냈던
그 자리. 근사 중복이 많은 코퍼스를 넣으면 조용히 터진다.

▲ **`exact` 만 지운다** (D-042). 판본 간 유사는 **지우면 안 된다** — 궤적 질의는 그 근사
중복을 다 모아야 답이 된다.
"""
from __future__ import annotations

from typing import Any

from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalResult


class DedupedRetriever(RetrieverBase):
    """내용이 **완전히 같은** 뒤쪽 후보를 버린다. 앞쪽(상위 순위)을 남긴다."""

    retriever_id = "deduped"
    version = "1"

    def __init__(self, base: RetrieverBase, chunks_by_id: dict,
                 overfetch: int = 2) -> None:
        """`overfetch` 배만큼 더 받아 지우고 `top_k` 로 자른다.

        🔴 **더 받지 않으면 중복을 지운 만큼 결과가 줄어든다** — "검색이 10개를 줬는데
        5개만 왔다" 가 조용히 생긴다.
        """
        self.base = base
        self.chunks = chunks_by_id
        self.overfetch = overfetch
        self.representation = base.representation

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        from rag.pipeline.dedup import dedup_exact
        res = self.base.search(query_vector, top_k * self.overfetch, config)
        kept, dropped = dedup_exact(
            res.hits, lambda h: (self.chunks[h.chunk_id].content
                                 if h.chunk_id in self.chunks else h.content_preview))
        kept = kept[:top_k]
        for i, h in enumerate(kept, start=1):
            h.rank = i                                   # 빈 자리를 메운 뒤 순위를 다시 매긴다
        res.hits = kept
        res.retriever_id = f"{self.retriever_id}({self.base.retriever_id})"
        # 🔴 **버린 것을 남긴다** — 조용히 줄이면 "왜 4개만 왔지" 를 못 짚는다
        res.stage_counts = {**(res.stage_counts or {}),
                            "dedup_dropped": len(dropped)}
        res.diagnostics = {**(res.diagnostics or {}),
                           "dedup_dropped_ids": [d["dropped"].chunk_id for d in dropped]}
        return res
