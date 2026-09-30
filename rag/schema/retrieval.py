"""층 6 — `Query` · `RetrievalResult`.

두 가지를 반드시 남긴다:

1. **`resolved_filters`** — 5판본이 같은 질문에 각각 답을 갖는다(C-01). 무엇을 골랐나보다
   **무엇을 버렸나**가 진단의 핵심이다. 시점 없이 물었을 때 실제로 오답이 났다(G-15).
2. **`score_breakdown`** — 합산 점수만 보면 G-07 같은 진단(키워드 0.243 vs 0.500)을
   낼 수 없다. dense·sparse 를 갈라 남긴다.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import FacetedModel, StrictModel
from rag.schema.chunk import Span


class Query(StrictModel):
    """질의 하나. 평가셋의 한 행이기도 하다."""

    query_id: str
    text: str = Field(min_length=1)
    asked_edition: str | None = None      # 질의가 명시한 시점. None = 안 밝혔다
    expected_kind: str = "answerable"     # answerable | null | false_premise
    # null·false_premise 를 평가셋에 반드시 넣는다(PLAN §4 Phase 4).
    # "모른다고 답해야 하는 질문" 이 없으면 hallucination 을 잴 수 없다
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(FacetedModel):
    """검색 결과 한 건."""

    rank: int = Field(ge=1)
    chunk_id: str
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    # {"dense": 0.774, "sparse": 0.243, "fused": 0.812}
    content_preview: str = ""
    span: Span | None = None
    edition: str | None = None


class RetrievalResult(StrictModel):
    """층 6 — 질의 하나에 대한 검색 결과 전체."""

    query_id: str
    experiment_id: str
    run_id: str | None = None             # RunManifest 와 잇는다. 어느 실행의 결과인가
    query_text: str

    resolved_filters: dict[str, Any] = Field(default_factory=dict)
    # {"edition": "2026-02", "resolved_by": "explicit_year_match",
    #  "candidates_rejected": ["2025-08", ...]}
    # ★ 버린 후보를 남긴다 — 판본을 잘못 고른 오답(G-15)의 원인을 여기서만 짚을 수 있다

    hits: list[RetrievalHit] = Field(default_factory=list)
    # 빈 리스트가 정답일 수 있다 — expected_kind=null 인 질의

    # ── 무엇이 어떻게 찾았나 — 결과가 이상할 때 층을 가르는 재료 ──────────
    retriever_id: str | None = None        # "dense_exact"
    retriever_version: str = "1"
    representation: str = "dense"          # dense | sparse | colbert | hybrid
    metric: str | None = None              # dot | cosine | l2
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    # 🔴 **Top-K 만 남기면 나중에 층을 못 가른다.** 청킹 문제인가 · embedding mismatch 인가 ·
    # 검색 문제인가를 분리하려면 질의·문서 양쪽의 모델·digest·차원·norm 이 있어야 한다

    timings_ms: dict[str, float] = Field(default_factory=dict)
    stage_counts: dict[str, int | None] = Field(default_factory=dict)
    # {"dense_k": 20, "sparse_k": 20, "after_fuse": 10, "after_rerank": None}
    # None = 그 단계를 안 돌렸다. 0 과 다르다 — 0 은 돌렸는데 아무것도 안 남은 것

    @model_validator(mode="after")
    def _ranks_are_dense_and_ordered(self) -> RetrievalResult:
        # rank 가 1..n 연속이 아니면 Recall@k·MRR 계산이 조용히 틀린다
        ranks = [h.rank for h in self.hits]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError(f"{self.query_id}: rank 가 1..n 연속이 아니다 — {ranks}")
        return self
