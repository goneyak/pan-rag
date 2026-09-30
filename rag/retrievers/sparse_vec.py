"""`sparse_vec` — **learned sparse.** bge-m3 가 낸 `{token_id: weight}` 로 찾는다.

**BM25 와 무엇이 다른가** — 둘 다 "글자로 찾는다" 지만 가중치의 출처가 다르다.

| | BM25 | learned sparse |
|---|---|---|
| 토큰 | 우리가 정한 규약(`NUM`·한글 2-gram) | 모델 토크나이저 |
| 가중치 | 말뭉치 통계(idf·tf) | **모델이 학습한 값** |
| 질의 확장 | 없다 — 질의에 있는 토큰만 | 모델이 관련 토큰에 가중치를 준다 |

그래서 **BM25 를 대체하는 게 아니라 다른 자리를 본다.** BM25 는 `2025.11` 같은
*우리가 겨냥한* 문자열에 강하고, learned sparse 는 표기가 달라도 모델이 같은 토큰으로
보내주는 자리에 강하다. 어느 쪽이 이 코퍼스에 맞는지는 **재봐야 안다.**

🔴 **질의 sparse 는 `config["query_sparse"]` 로 받는다.** `search(query_vector, …)` 의
`query_vector` 는 dense 다 — sparse 를 그 자리에 넣으면 `HybridRRFRetriever` 가
dense 검색기에게도 같은 인자를 넘기므로 **한쪽이 반드시 깨진다.**
`BM25Retriever` 가 `config["query_text"]` 를 받는 것과 **같은 규약**이다.

▲ **색인과 같은 모델이어야 한다.** token_id 는 토크나이저가 정하므로 모델이 다르면
같은 정수가 다른 토큰을 뜻한다. `check_compatible` 이 `model_digest` 로 막는다.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from rag import registry
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


@registry.register("retriever", "sparse_vec")
class SparseVectorRetriever(RetrieverBase):
    retriever_id = "sparse_vec"
    version = "1"
    representation = "sparse"

    def __init__(self, weights: list[dict[str, float]], doc_meta,
                 chunks_by_id: dict | None = None) -> None:
        """`weights` 는 **행 순서**가 `doc_meta` 와 같은 `{token_id: weight}` 목록.

        🔴 **행 순서가 계약이다** — `extra_refs["sparse"]` 의 `#i` 와 같아야 한다.
        어긋나면 엉뚱한 청크에 점수를 주고 **점수는 멀쩡해 보인다**
        (`DenseExactRetriever` 와 같은 함정이고, 여기가 더 위험하다 — 벡터는 차원이
        안 맞으면 터지지만 dict 는 그냥 매칭이 줄어든다).
        """
        if len(weights) != len(doc_meta):
            raise ValueError(
                f"sparse {len(weights)}행 ≠ 메타 {len(doc_meta)}행 — 행 순서 계약이 깨졌다")
        self.meta = doc_meta
        self.chunks = chunks_by_id or {}

        # 역색인: token_id → [(행, weight)]. 질의 토큰이 보통 수십 개라 전수보다 훨씬 싸다
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, w in enumerate(weights):
            for tok, val in w.items():
                self.postings[str(tok)].append((i, float(val)))

    def score_all(self, query_weights: dict[str, float]) -> dict[int, float]:
        """행 → 점수. **공통 토큰의 weight 곱의 합** (FlagEmbedding 의 lexical matching).

        **0점 문서는 안 담는다** — 희소하고, 담으면 순위에 의미 없는 동점이 쌓인다.
        ▲ HANDOFF 함정의 `nan` 은 *dense+sparse 가중합*에서 났다. 여기는 곱의 합이라
        0 이 나올 뿐 `nan` 이 안 난다. 융합은 RRF 가 순위로만 하므로 그쪽도 안전하다
        """
        scores: dict[int, float] = defaultdict(float)
        for tok, qv in query_weights.items():
            for i, dv in self.postings.get(str(tok), ()):
                scores[i] += float(qv) * dv
        return {i: s for i, s in scores.items() if s > 0}

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        qw = config.get("query_sparse")
        if not qw:
            # 🔴 조용히 빈 결과를 내지 않는다 — 질의 sparse 없이 이 검색기는 성립하지 않는다.
            # `None`(안 만들었다)과 `{}`(만들었는데 토큰 0) 둘 다 여기서 걸린다:
            # 어느 쪽이든 **배선이 잘못된 것**이고, 빈 순위를 내면 hybrid 가 dense 단독이 된다
            raise ValueError(
                "sparse_vec 은 config['query_sparse'] 를 요구한다 — "
                "임베더가 sparse 를 냈는지(`representations` 에 'sparse') 배선을 확인한다")

        scores = self.score_all(qw)
        order = sorted(scores, key=lambda i: -scores[i])[:int(top_k)]

        hits = []
        for rank, i in enumerate(order, start=1):
            m = self.meta[i]
            c = self.chunks.get(m.chunk_id)
            hits.append(RetrievalHit(
                rank=rank, chunk_id=m.chunk_id, score=float(scores[i]),
                score_breakdown={"sparse": float(scores[i])},
                content_preview=(c.content[:160] if c else ""),
                span=c.span if c else None,
                facets=c.facets if c else {},
            ))
        return RetrievalResult(
            query_id=config.get("query_id", "q"),
            experiment_id=config.get("experiment_id", "ad-hoc"),
            run_id=config.get("run_id"),
            query_text=config.get("query_text", ""), hits=hits,
            retriever_id=self.retriever_id, retriever_version=self.version,
            representation=self.representation, metric="lexical_dot",
            stage_counts={"dense_k": None, "sparse_k": len(hits),
                          "after_fuse": None, "after_rerank": None},
            diagnostics=self._diag({**config,
                                    "diagnostics": self._auto_check(self.meta, config)}),
        )
