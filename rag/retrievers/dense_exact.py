"""`dense_exact` — 전수 비교. **224청크에서는 이게 맞다.**

**ANN 을 지금 안 넣는 이유** — HNSW·IVF 는 근사라 *검색 알고리즘 오차*라는 변수를
하나 더 만든다. 청킹·임베딩을 재려는데 검색기가 흔들리면 원인을 못 가른다.
224 × 1024 면 행렬곱 한 번이라 인덱스가 필요 없다.

규모가 커지면 `dense_ann` 이 따로 생긴다 — **같은 계약, 다른 부품.**
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


@registry.register("retriever", "dense_exact")
class DenseExactRetriever(RetrieverBase):
    retriever_id = "dense_exact"
    version = "1"
    representation = "dense"

    def __init__(self, vectors, doc_meta, chunks_by_id: dict | None = None) -> None:
        """`vectors` 는 `(N, dim)` numpy 배열, `doc_meta` 는 같은 순서의 `EmbeddingResult`.

        **행 순서가 계약이다** — `vector_ref` 의 `#i` 와 같아야 한다.
        어긋나면 엉뚱한 청크를 돌려주고 점수는 멀쩡해 보인다.
        """
        self.V = vectors
        self.meta = doc_meta
        self.chunks = chunks_by_id or {}

    def search(self, query_vector, top_k, config):
        import numpy as np

        # 🔴 질의 메타가 오면 **여기서 관문을 돌린다.** 안 오면 `_diag` 가 "안 쟀다" 를 남긴다 —
        # 전에는 호출부가 빠뜨려도 예외도 경고도 없이 점수가 멀쩡하게 나왔다 `[실측 2026-09-17]`
        diag = self._auto_check(self.meta, config)
        q = np.asarray(query_vector, dtype=self.V.dtype)
        metric = self.resolve_metric(config.get("metric"),
                                     self.meta[0].normalized if self.meta else None)
        if metric == "dot":
            scores = self.V @ q
        elif metric == "cosine":
            # 🔴 정규화가 안 돼 있으면 **실제로 나눠야** 한다 — 안 그러면 긴 벡터가 이긴다
            denom = np.linalg.norm(self.V, axis=1) * np.linalg.norm(q)
            scores = (self.V @ q) / np.where(denom == 0, 1.0, denom)
        elif metric == "l2":
            scores = -np.linalg.norm(self.V - q, axis=1)   # 가까울수록 높게
        else:
            raise ValueError(f"모르는 metric: {metric}")

        k = min(int(top_k), len(scores))
        order = np.argsort(-scores)[:k]

        hits = []
        for rank, i in enumerate(order, start=1):
            m = self.meta[int(i)]
            c = self.chunks.get(m.chunk_id)
            hits.append(RetrievalHit(
                rank=rank, chunk_id=m.chunk_id, score=float(scores[int(i)]),
                score_breakdown={"dense": float(scores[int(i)])},
                content_preview=(c.content[:160] if c else ""),
                span=c.span if c else None,
                facets=c.facets if c else {},
            ))
        return RetrievalResult(
            query_id=config.get("query_id", "q"),
            experiment_id=config.get("experiment_id", "ad-hoc"),
            run_id=config.get("run_id"),
            query_text=config.get("query_text", ""),
            hits=hits,
            retriever_id=self.retriever_id, retriever_version=self.version,
            representation=self.representation, metric=metric,
            stage_counts={"dense_k": k, "sparse_k": None,
                          "after_fuse": None, "after_rerank": None},
            # None = **그 단계를 안 돌렸다.** 0 과 다르다 — 0 은 돌렸는데 안 남은 것
            diagnostics=self._diag({**config, "diagnostics": diag}, metric=metric),
        )
