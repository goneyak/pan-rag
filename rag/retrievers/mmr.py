"""MMR — **관련도만 보지 않고 중복을 뺀다.** 모델도 추론도 필요 없다.

    MMR(d) = λ · rel(d)  −  (1−λ) · max_{s∈선택됨} sim(d, s)

**왜 이 프로젝트에 필요한가** — `[실측 2026-09-15]` 오늘 추가한 `All@k` 가 드러낸 것:

    근거 2개 이상인 문항 14건 중 @5 에서 **전부 회수한 것은 3건**
    Q40(temporal_trend) 은 gold 4건 중 **1건**만 회수하고 통과로 잡혔다

`temporal_trend`·`crossref_cross` 는 **여러 호의 같은 표**를 다 모아야 답이 된다.
그런데 판본마다 거의 동일한 표가 5개 있어서(V34 진단) **한 호의 유사 청크들이 top-5 를
먹고 다른 호가 못 들어온다.** 관련도 순으로만 세우면 구조적으로 그렇게 된다.
MMR 은 "이미 고른 것과 비슷한 것" 을 깎으므로 정확히 이 자리를 푼다.

🔴 **리랭커(`RerankerBase`)가 아니다.** 리랭커는 `score(query, docs) -> [점수]` 로
**각 문서를 독립적으로** 채점한다. MMR 은 *이미 무엇을 골랐는지*에 따라 다음 점수가
달라지는 **순차 선택**이라 그 계약에 안 들어간다. 억지로 끼우면 계약이 거짓이 된다.

## 유사도 출처가 축이다 — `similarity`

`[실측 2026-09-15]` **내용 유사도(`content`)로 재면 이 코퍼스에서 역효과가 난다.**
Q39 의 gold 4건(판본별 같은 GDP 성장률 표)끼리 코사인 **평균 0.789**(0.735~0.834)다.
`temporal_trend` 는 그 **근사 중복 4개를 다 모아야** 답이 되는데, MMR 은 1번을 고른 순간
나머지에 0.73~0.83 페널티를 물린다 — **회수해야 할 것을 정확히 깎는다.**
측정: 근거2+ 14건에서 All@5 3/14 → 3/14 (무효), 총점 21 → 20.

    λ 조절로 안 된다. λ↓ 는 더 나빠지고 λ↑ 는 plain dense 로 수렴한다 — **부호가 틀린 것**이다.

그래서 `similarity="meta"` 를 둔다. 페널티를 **내용이 아니라 `edition` 일치**로 매긴다:

    sim(d, s) = 1.0 if d.edition == s.edition else 0.0

한 판본을 고르면 그 판본의 다른 청크만 깎이고 **다른 판본은 안 깎인다** →
사실상 판본별 round-robin. 근사 중복을 살리면서 판본 커버리지를 넓힌다.
`All@k` 가 겨냥한 문제의 실체가 "다양성 부족" 이 아니라 **"판본 커버리지 부족"** 이었다.

▲ **λ 가 새 축이다.** 기본 0.7 은 관례값이고, 이 코퍼스에서 맞는지는 **재봐야 안다.**
축을 하나 늘리는 것이므로 첫 판에서는 0.7 로 고정하고 그것만 비교한다.

▲ **관련도와 유사도의 척도를 맞춰야 한다.** 후보 점수는 검색기마다 범위가 다르다
(dense cosine 0.4~0.7 · RRF 0.03 · cross-encoder logit −10~10). 그래서 후보 집합 안에서
**min-max 정규화**한다 — 절대값을 버리고 상대 순서만 쓴다는 뜻이고, 그게 이 층의 한계다.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rag.retrievers.base import RetrieverBase

# 🔴 **`numpy` 를 최상단에서 import 하지 않는다.** `rag.retrievers` 를 불러오는 것만으로
# numpy 가 필요해지면 계약 테스트처럼 numpy 없이 도는 경로가 통째로 죽는다.
# `dense_exact.py` 가 이미 `def search` 안에서 import 하는 이유가 그것이다 —
# 그 규약을 안 따랐다가 테스트 5건이 깨졌다(실측 2026-09-15).
if TYPE_CHECKING:          # 타입 힌트 전용 — 런타임에는 안 돈다
    import numpy as np
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class MMRRetriever(RetrieverBase):
    retriever_id = "mmr"
    version = "1"

    def __init__(self, base: RetrieverBase, vectors_by_id: dict[str, "np.ndarray"],
                 lambda_: float = 0.7, candidate_k: int = 100,
                 similarity: str = "content") -> None:
        """`similarity` 가 **무엇을 중복으로 볼 것인가**를 정한다 (위 머리말 참조).

        - `content` — 색인의 dense 벡터로 코사인. **새로 임베딩하지 않는다.**
          비용은 후보 수의 제곱 내적뿐이다(100² = 1만, 무시할 수준)
        - `meta` — `edition` 일치 여부(0/1). 벡터를 안 쓴다. 판본 커버리지를 넓힌다
        """
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError(f"lambda 는 0~1 이다: {lambda_}")
        if similarity not in ("content", "meta"):
            raise ValueError(f"similarity 는 content|meta 다: {similarity}")
        self.base = base
        self.vecs = vectors_by_id
        self.lambda_ = lambda_
        self.candidate_k = candidate_k
        self.similarity = similarity
        self.representation = base.representation

    def _sim_matrix(self, hits) -> "np.ndarray":
        import numpy as np          # 지연 import — 위 주석 참조
        """후보끼리의 "중복" 행렬. **무엇을 중복으로 보는지가 이 층의 핵심 결정이다.**"""
        if self.similarity == "meta":
            # 🔴 판본이 없는 청크는 **서로 다르다고 보지 않는다** — None 끼리 같다고 보면
            # 판본 미설정 청크가 한 덩어리로 묶여 조용히 깎인다.
            # D-029 로 채워지므로 지금은 전부 있지만, 없으면 그 사실이 드러나야 한다
            eds = [h.edition for h in hits]
            if any(e is None for e in eds):
                raise ValueError(
                    f"MMR(similarity=meta) 는 판본을 요구한다 — 없는 후보 "
                    f"{sum(1 for e in eds if e is None)}건. D-029(색인 조립에서 채움)를 확인한다")
            return np.array([[1.0 if a == b else 0.0 for b in eds] for a in eds],
                            dtype=np.float32)

        ids = [h.chunk_id for h in hits]
        missing = [c for c in ids if c not in self.vecs]
        if missing:
            raise ValueError(f"MMR(content) 는 문서 벡터를 요구한다 — 없는 후보 "
                             f"{len(missing)}건: {missing[:3]}")
        M = np.stack([self.vecs[c] for c in ids]).astype(np.float32)
        # 정규화 여부를 가정하지 않는다 — 안 하면 긴 벡터가 무조건 비슷해 보인다
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        M = M / np.where(norms == 0, 1.0, norms)
        return M @ M.T

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        cand = self.base.search(query_vector, self.candidate_k, config)
        if len(cand.hits) <= 1:
            return cand

        ids = [h.chunk_id for h in cand.hits]
        S = self._sim_matrix(cand.hits)

        import numpy as np          # 지연 import — 위 주석 참조
        raw = np.array([h.score for h in cand.hits], dtype=np.float32)
        lo, hi = float(raw.min()), float(raw.max())
        rel = (raw - lo) / (hi - lo) if hi > lo else np.ones_like(raw)

        chosen: list[int] = []
        rest = list(range(len(ids)))
        k = min(int(top_k), len(ids))
        while len(chosen) < k:
            if not chosen:
                # 첫 건은 관련도 1위. 다양성은 두 번째부터 의미가 있다
                nxt = max(rest, key=lambda i: rel[i])
            else:
                nxt = max(rest, key=lambda i:
                          self.lambda_ * rel[i] - (1 - self.lambda_) * max(S[i][j] for j in chosen))
            chosen.append(nxt)
            rest.remove(nxt)

        hits = []
        for rank, i in enumerate(chosen, start=1):
            src = cand.hits[i]
            penalty = (max(float(S[i][j]) for j in chosen if j != i) if len(chosen) > 1 else 0.0)
            hits.append(RetrievalHit(
                rank=rank, chunk_id=src.chunk_id, score=float(rel[i]),
                # **무엇을 깎았는지 남긴다** — 다양성이 실제로 작동했는지 이걸로만 본다
                score_breakdown={**src.score_breakdown,
                                 "mmr_rel": float(rel[i]),
                                 "mmr_max_sim": penalty,
                                 "mmr_similarity": 1.0 if self.similarity == "meta" else 0.0,
                                 "candidate_rank": float(src.rank)},
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))
        return RetrievalResult(
            query_id=cand.query_id, experiment_id=cand.experiment_id, run_id=cand.run_id,
            query_text=cand.query_text, hits=hits,
            retriever_id=f"{self.retriever_id}({self.base.retriever_id})",
            retriever_version=self.version, representation=self.representation,
            metric=f"mmr_{self.similarity}_l{self.lambda_}",
            stage_counts={**cand.stage_counts, "after_fuse": len(hits)},
            diagnostics=self._diag({**config, "diagnostics": cand.diagnostics},
                                   lambda_=self.lambda_, candidate_k=self.candidate_k,
                                   similarity=self.similarity),
        )
