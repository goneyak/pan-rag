"""dense + sparse 결합. **점수가 아니라 순위로 합친다** (RRF).

왜 점수를 안 더하나 — dense 의 cosine 은 대략 0.4~0.7 에 몰려 있고 BM25 는
0~30 대까지 벌어진다. 그대로 더하면 **BM25 가 언제나 이긴다.** 정규화를 하면
이번엔 *어떻게 정규화하느냐*가 새 튜닝 축이 되고, 질의마다 분포가 달라
min-max 는 한 문서짜리 결과에서 무너진다.

**RRF(Reciprocal Rank Fusion)** 는 점수를 버리고 순위만 쓴다.

    score(d) = Σ_r  1 / (k + rank_r(d))          k = 60 (표준)

- 두 검색기의 점수 척도를 몰라도 된다 → **정규화 튜닝 축이 안 생긴다**
- `k=60` 은 원 논문(Cormack et al. 2009)의 값이고 **첫 판에서 안 건드린다** —
  건드리면 "hybrid 가 듣는가" 와 "k 가 듣는가" 가 섞인다

▲ **RRF 가 버리는 것**: "1위가 압도적으로 좋았다" 는 정보. 1위와 2위의 점수 차가
100배든 1.01배든 RRF 에는 `1/61` 과 `1/62` 로만 들어간다. 그 정보가 필요해지면
그때 가중 점수 결합을 **별도 구성으로** 추가하고 비교한다 — 바꾸지 말고 늘린다.
"""
from __future__ import annotations

from typing import Any

from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class HybridRRFRetriever(RetrieverBase):
    retriever_id = "hybrid_rrf"
    version = "1"
    representation = "hybrid"

    def __init__(self, dense, sparse, k: int = 60, candidate_k: int = 100) -> None:
        """`candidate_k` 는 **각 검색기에서 몇 위까지 받아올 것인가**.

        top_k 만큼만 받으면 한쪽에서 11위인 문서가 영영 못 올라온다 —
        `[실측]` 이 코퍼스의 gold 는 15/17 이 **top-70 안**에 있다. 100 은 그걸 덮는 값이다.
        """
        self.dense, self.sparse = dense, sparse
        self.k, self.candidate_k = k, candidate_k

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        d = self.dense.search(query_vector, self.candidate_k, config)
        s = self.sparse.search(query_vector, self.candidate_k, config)

        rank_d = {h.chunk_id: h.rank for h in d.hits}
        rank_s = {h.chunk_id: h.rank for h in s.hits}
        by_id = {h.chunk_id: h for h in list(d.hits) + list(s.hits)}

        fused: dict[str, float] = {}
        for cid in by_id:
            v = 0.0
            if cid in rank_d:
                v += 1.0 / (self.k + rank_d[cid])
            if cid in rank_s:
                v += 1.0 / (self.k + rank_s[cid])
            fused[cid] = v

        order = sorted(fused, key=lambda c: -fused[c])[:int(top_k)]
        hits = []
        for rank, cid in enumerate(order, start=1):
            src = by_id[cid]
            hits.append(RetrievalHit(
                rank=rank, chunk_id=cid, score=fused[cid],
                # 🔴 **어느 쪽이 데려왔는지 남긴다.** 이게 없으면 hybrid 가 이겨도
                # dense 덕인지 sparse 덕인지 못 가른다 — 다음 판의 근거가 사라진다
                score_breakdown={
                    "fused": fused[cid],
                    "dense_rank": float(rank_d.get(cid, 0)),
                    "sparse_rank": float(rank_s.get(cid, 0)),
                },
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))
        return RetrievalResult(
            query_id=config.get("query_id", "q"),
            experiment_id=config.get("experiment_id", "ad-hoc"),
            run_id=config.get("run_id"),
            query_text=config.get("query_text", ""), hits=hits,
            retriever_id=self.retriever_id, retriever_version=self.version,
            representation=self.representation, metric=f"rrf_k{self.k}",
            stage_counts={"dense_k": len(d.hits), "sparse_k": len(s.hits),
                          "after_fuse": len(hits), "after_rerank": None},
            # 🔴 `candidate_k` 는 **앞 코퍼스 골든셋 유래**다("gold 15/17 이 top-70 안").
            # `metric` 에 `k` 만 남기고 있어서 런 기록으로 재현이 안 됐다
            diagnostics=self._diag(config, children=(d, s),
                                   rrf_k=self.k, candidate_k=self.candidate_k),
        )
