"""후보 검색기 + 리랭커. **두 층을 한 검색기처럼 보이게 감싼다.**

    base(candidate_k) → reranker → top_k

`[실측 2026-09-15]` 왜 이 구성인가:

  · hybrid 는 **@10 회수를 늘리고 @5 정렬을 흐트린다**
    (Hit@10 25→28 · All@10 21→24 인데 통과 21→19)
  · 그 손실 4건이 전부 **후보 안에 있으면서 순위만 밀린** 것이었다.
    V14 는 dense 1위였는데 RRF 가 6위로 내렸다 — 양쪽에서 고른 문서가
    한쪽 1위를 이기는 RRF 의 구조적 성질이다
  ⇒ **hybrid 순위를 최종으로 쓰지 않는다.** 후보만 받고 순서는 리랭커가 다시 세운다.

🔴 **`candidate_k` 가 이 구성의 상한이다.** 후보에 없는 것은 리랭커가 못 올린다.
gold 15/17 이 dense 전체 top-70 안이라 **100** 을 기본값으로 둔다.
"""
from __future__ import annotations

from typing import Any
import math

from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class RerankedRetriever(RetrieverBase):
    retriever_id = "reranked"
    version = "1"

    def __init__(self, base: RetrieverBase, reranker, chunks_by_id: dict,
                 candidate_k: int = 100) -> None:
        """`chunks_by_id` 를 **명시적으로 받는다.** 검색기에서 꺼내오지 않는다.

        🔴 `[실측 2026-09-15]` 처음엔 `getattr(base, "chunks", {})` 로 꺼냈다.
        `DenseExactRetriever` 에는 그 속성이 있지만 **`HybridRRFRetriever` 에는 없다**
        (`self.dense`·`self.sparse` 만 갖는다). 그래서 조용히 `{}` 가 되고
        리랭커가 **160자 `content_preview`** 로 채점했다 —
        통과 16/38 · `retrieval_miss` 18건. 켜기 전보다 나빴다.
        **없으면 터뜨린다** — 조용히 나빠지는 것이 이 층에서 가장 비싼 실패다.
        """
        if not chunks_by_id:
            raise ValueError("리랭커는 청크 본문을 요구한다 — chunks_by_id 가 비었다")
        self.base = base
        self.reranker = reranker
        self.chunks = chunks_by_id
        self.candidate_k = candidate_k
        self.representation = base.representation

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        qt = config.get("query_text", "")
        if not qt:
            # 리랭커는 **질의 텍스트**를 읽는다. 벡터로는 못 한다
            raise ValueError("리랭킹은 config['query_text'] 를 요구한다")

        cand = self.base.search(query_vector, self.candidate_k, config)
        if not cand.hits:
            return cand

        # 🔴 리랭커에는 **`content_preview` 가 아니라 본문 전체**를 준다.
        # preview 는 160자라 표의 첫 줄만 들어가고, 그러면 리랭커가 판단할 근거가 없다
        missing = [h.chunk_id for h in cand.hits if h.chunk_id not in self.chunks]
        if missing:
            # 조용히 preview 로 떨어지지 않는다 — 그러면 왜 나빠졌는지 알 수 없다
            raise ValueError(f"본문이 없는 후보 {len(missing)}건: {missing[:3]}")
        docs = [self.chunks[h.chunk_id].content for h in cand.hits]
        scores = self.reranker.score(qt, docs)
        if len(scores) != len(docs) or any(not math.isfinite(float(s)) for s in scores):
            raise ValueError("reranker must return one finite score per candidate")

        order = sorted(range(len(cand.hits)), key=lambda i: -scores[i])[:int(top_k)]
        hits = []
        for rank, i in enumerate(order, start=1):
            src = cand.hits[i]
            hits.append(RetrievalHit(
                rank=rank, chunk_id=src.chunk_id, score=float(scores[i]),
                # **후보 단계 순위를 남긴다** — 리랭커가 무엇을 얼마나 움직였는지
                # 이게 없으면 알 수 없다. 다음 판의 진단 재료다
                score_breakdown={**src.score_breakdown,
                                 "rerank": float(scores[i]),
                                 "candidate_rank": float(src.rank)},
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))
        return RetrievalResult(
            query_id=cand.query_id, experiment_id=cand.experiment_id, run_id=cand.run_id,
            query_text=qt, hits=hits,
            retriever_id=f"{self.retriever_id}({self.base.retriever_id})",
            retriever_version=self.version,
            representation=self.representation,
            metric=f"rerank:{self.reranker.reranker_id}",
            stage_counts={**cand.stage_counts, "after_rerank": len(hits)},
            diagnostics=cand.diagnostics,
        )
