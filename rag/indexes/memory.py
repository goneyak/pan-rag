"""`memory_dense` — 메모리 안의 전수 비교 색인. **지금 쓰는 그 경로다.**

🔴 **검색을 새로 구현하지 않는다.** `DenseExactRetriever` 를 **그대로 감싼다** —
다시 쓰면 *"결과가 같다"* 를 보증할 수 없고, 부동소수 연산이 한 줄만 달라져도
순위가 뒤집힌다. 감싸면 **exact 가 구조로 보장된다.**

이 어댑터가 새로 갖는 것은 **처분(disposition)** 하나다 — 무엇이 색인에 들어갔고
무엇이 왜 빠졌나. 전엔 그 판단이 `runners/embed_run.py` 안에 있었고
결과는 `excluded.jsonl` **파일로만** 존재했다.

▲ **파일을 대체하지 않는다.** 1차에서는 `IndexBuildResult` 가 **런타임 사실**이고
`excluded.jsonl` 은 그 **직렬화**로 병행한다 — 색인 추상화 도입과 artifact 형식 이전을
한 작업에 섞지 않기 위해서다.
"""
from __future__ import annotations

from typing import Any, Sequence

from rag import registry
from rag.indexes.base import IndexBase, IndexBuildResult, IndexExclusion
from rag.schema.index_candidate import BackendOutcome, BackendPlanDecision
from rag.retrievers.dense_exact import DenseExactRetriever


@registry.register("index", "memory_dense")
class MemoryDenseIndex(IndexBase):
    index_id = "memory_dense"
    version = "1"

    def __init__(self) -> None:
        self._retriever: DenseExactRetriever | None = None
        self._result: IndexBuildResult | None = None

    # ── backend 수용 규칙 — **한 곳** ────────────────────────────────────
    @staticmethod
    def _over_limit(text: str, max_chars: int) -> bool:
        """이 backend 가 **물리적으로** 못 받는가.

        🔴 **적격성이 아니다** (P0-1 · P-061). *"검색 대상으로 삼아도 되는가"* 는
        `EligibilityOutcome` 이 답하고, 여기는 *"이 backend 가 받을 수 있는가"* 만 답한다.
        3,272자 표가 그 차이다 — **검색 가치는 있고 한도는 넘는다.** 합치면 의미가 망가진다.

        ▲ **임계값도 결과도 바꾸지 않았다** — 층위와 이름만 바로잡았다 (Phase 1b).
        """
        return len(text) > max_chars

    def plan_candidates(self, candidates: Sequence, *, max_chars: int
                        ) -> tuple[list, tuple[BackendPlanDecision, ...]]:
        """`IndexCandidate[]` → (받을 것, **판정 전건**).

        🔴 **판정을 전건 돌려준다** — `plan()` 은 *제외된 것만* 돌려줘서
        *"candidate = accepted + rejected + error"* 회계를 밖에서 세야 했다.
        전건을 주면 **회계가 닫힌다** (설계 §13).
        """
        keep, decisions = [], []
        for c in candidates:
            if self._over_limit(c.content, max_chars):
                decisions.append(BackendPlanDecision(
                    candidate_id=c.candidate_id,
                    outcome=BackendOutcome.REJECTED_BY_BACKEND,
                    reason=f"chars>{max_chars}",
                    backend_id=self.index_id, backend_version=self.version,
                    # ▲ 사람이 보는 부가 정보다. **판정에 쓰지 않는다**
                    detail={"chunk_id": c.chunk_id, "chars": len(c.content),
                            "preview": c.content[:120]}))
            else:
                keep.append(c)
                decisions.append(BackendPlanDecision(
                    candidate_id=c.candidate_id, outcome=BackendOutcome.ACCEPTED,
                    reason="한도 이내", backend_id=self.index_id,
                    backend_version=self.version))
        return keep, tuple(decisions)

    # ── plan (청크 경로 — `build()` 와 계약 테스트가 쓴다) ──────────────────
    def plan(self, chunks: Sequence, *, max_chars: int):
        """무엇이 들어가고 무엇이 왜 빠지나. **임베딩 전에 알 수 있다.**

        🔴 **자르지 않고 뺀다.** 잘라 넣으면 표의 뒷부분이 사라진 것을 아무도 모른 채
        검색이 *"성공"* 했다고 보고한다. 빼면 최소한 처분에 남는다.

        ▲ 공개한 이유는 **진입점이 임베딩 전에 처분을 알려야** 하기 때문이다.
        `build()` 가 이 함수를 쓰므로 **규칙은 여전히 한 곳**이다 — 두 벌이 되지 않는다.
        """
        keep, drop = [], []
        for c in chunks:
            # 🔴 **규칙은 `_over_limit` 하나다** — `plan_candidates` 와 두 벌이 되면
            # 한쪽만 고쳐져 청크 경로와 candidate 경로가 조용히 갈린다
            (drop if self._over_limit(c.content, max_chars) else keep).append(c)
        excluded = tuple(
            IndexExclusion(
                chunk_id=c.chunk_id, reason=f"chars>{max_chars}",
                # ▲ 사람이 보는 부가 정보다. **판정에 쓰지 않는다**
                # `page` 는 옛 키(unit 순번) — unit 을 옆에 둬야 쪽인지 슬라이드인지 읽힌다 (P-064)
                detail={"lane": c.lane.value, "unit": c.span.unit, "page": c.span.page_start,
                        "chars": len(c.content), "preview": c.content[:120]})
            for c in drop)
        return keep, excluded

    # ── build ────────────────────────────────────────────────────────────
    def build(self, chunks: Sequence, *, embed, max_chars: int) -> IndexBuildResult:
        """처분을 정하고, 남은 것만 임베딩해 색인을 세운다."""
        keep, excluded = self.plan(chunks, max_chars=max_chars)
        vectors, meta = embed(keep)
        self._retriever = DenseExactRetriever(vectors, meta,
                                              {c.chunk_id: c for c in keep})
        # 🔴 **순서는 임베딩 결과가 정한다** — 입력 순서가 아니다.
        # `vector_ref` 의 `#i` 와 같아야 하므로 `meta` 를 따라간다
        self._result = IndexBuildResult(
            indexed_ids=tuple(m.chunk_id for m in meta), excluded=excluded)
        return self._result

    # ── search ───────────────────────────────────────────────────────────
    def search(self, query_vector, top_k: int, config: dict):
        if self._retriever is None:
            raise RuntimeError("build() 를 먼저 부른다 — 색인이 비었다")
        return self._retriever.search(query_vector, top_k, config)

    # ── 이미 만들어진 artifact 를 얹는다 (적재 경로) ──────────────────────
    @classmethod
    def from_vectors(cls, vectors, meta, chunks_by_id: dict | None = None,
                     excluded: Sequence[IndexExclusion] = ()) -> "MemoryDenseIndex":
        """디스크에서 읽은 벡터로 색인을 세운다. **`build` 를 다시 돌리지 않는다.**

        ▲ 적재는 build 와 다른 일이다 — 임베딩을 다시 하지 않고, 처분은 **읽어온 것**이다.
        """
        ix = cls()
        ix._retriever = DenseExactRetriever(vectors, meta, chunks_by_id or {})
        ix._result = IndexBuildResult(
            indexed_ids=tuple(m.chunk_id for m in meta), excluded=tuple(excluded))
        return ix

    @property
    def build_result(self) -> IndexBuildResult:
        if self._result is None:
            raise RuntimeError("build() 도 from_vectors() 도 안 불렀다")
        return self._result

    def describe(self) -> dict[str, Any]:
        r = self.build_result
        return {"index_id": self.index_id, "version": self.version,
                "indexed": r.n_indexed, "excluded": len(r.excluded)}
