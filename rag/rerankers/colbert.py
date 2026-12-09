"""bge-m3 의 **ColBERT 헤드**로 재점수 — late interaction.

**cross-encoder 와 기제가 다르다.** 그게 이 어댑터의 존재 이유다.

    cross-encoder  질의+문서를 **한 입력**으로 붙여 attention 을 태운다. 정확하고 느리다
    ColBERT        질의 토큰 × 문서 토큰 유사도 행렬 → 토큰별 최대값 합. 중간이다
                       score = Σ_i max_j  q_i · d_j

**왜 이 코퍼스에 맞을 수 있나** — ColBERT 는 **토큰 수준 정확 대응**을 본다.
`[실측 2026-09-15]` 실패의 큰 덩어리가 *판본·시점 토큰*(`2025.11월` vs `2026.2월`)이었고
dense 단일 벡터는 그것을 평균에 묻는다. ColBERT 는 그 토큰이 따로 남는다.

▲ **BM25 와도 다르다.** BM25 는 글자가 *같아야* 하고 ColBERT 는 *의미적으로 가까운 토큰*도
잡는다. 그래서 BM25 가 표를 강등한 문제(어휘가 적어서)를 덜 겪는다.

🔴 **모델이 dense 와 같은 bge-m3 다.** 같은 모델의 다른 헤드를 쓰는 것이라
"모델을 바꿨다" 가 아니라 **"같은 모델에서 더 꺼내 썼다"** 로 읽어야 한다.
색인은 dense 벡터만 저장했으므로 **ColBERT 벡터는 질의 때마다 다시 계산한다** — 그래서 느리다.
"""
from __future__ import annotations

from typing import Any, Sequence

from rag import registry
from rag.guards.transport import cached_model_path
from rag.rerankers.base import RerankerBase, RerankerError


@registry.register("reranker", "bge_m3_colbert")
class ColbertReranker(RerankerBase):
    reranker_id = "bge_m3_colbert"
    version = "1"

    def __init__(self, model_name: str = "BAAI/bge-m3", use_fp16: bool = True,
                 batch_size: int = 8, max_length: int = 2048) -> None:
        """`max_length` 를 cross-encoder 와 **같은 값**으로 둔다 —
        두 리랭커를 비교할 때 절단 한도가 다르면 무엇을 비교하는지 알 수 없다."""
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    @classmethod
    def capability(cls) -> dict[str, Any]:
        try:
            import FlagEmbedding  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            return {"available": False, "reason": f"의존성 없음: {exc}"}
        return {"available": True, "reason": None}

    def _load(self):
        if self._model is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
            except ImportError as exc:
                raise RerankerError(f"FlagEmbedding 이 없다: {exc}")
            self._model = BGEM3FlagModel(cached_model_path(self.model_name), use_fp16=self.use_fp16)
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        m = self._load()
        # `compute_score` 에 colbert 가중만 주면 late interaction 점수만 나온다.
        # dense·sparse 가중을 0 으로 두는 것이 **이 어댑터가 무엇을 재는지 고정하는 방법**이다
        pairs = [[query, d] for d in documents]
        out = m.compute_score(pairs, batch_size=self.batch_size,
                              max_passage_length=self.max_length,
                              weights_for_different_modes=[0.0, 0.0, 1.0])
        # 반환은 dict — 'colbert' 키를 쓴다. 'colbert+sparse+dense' 는 가중합이라 다른 것이다
        vals = out["colbert"] if isinstance(out, dict) else out
        return [float(x) for x in (vals if isinstance(vals, list) else [vals])]
