"""호환성 경계 — **검사를 통과하지 않은 색인·질의 조합은 검색할 수 없다.**

🔴 왜 래퍼인가 (check_compatible 강제 · 2026-09-29). 전엔 `check_compatible` 이 계약 메서드로만 있고
러너 둘(`eval_run`·`query`)이 첫 질의에서 **손으로** 불렀다. 나머지 러너·검색기 10종의 `search()` 는
아무도 안 불렀다 — 다른 공간의 벡터로 검색해도 예외도 경고도 없고 점수는 멀쩡했다 `[실측 2026-09-17]`.
각 `search()` 에 박으면 10곳 중 하나가 빠지고 래퍼 안에서 여러 번 검사한다. 그래서 **조립 경계
(`wiring.build_retriever`) 가 체인 전체를 이 래퍼 하나로 감싼다** — 검사는 첫 질의에서 **정확히 한 번**,
실패하면 안쪽 검색기는 **한 번도 돌지 않는다**(부분 결과 없음).

질의 메타는 첫 질의 벡터의 차원을 알아야 완성되므로(`dimension`) 만드는 시점이 아니라 첫 `search()` 에서 잰다.

🔴 **무엇을 대조하나는 질의 표현(`query_space`)이 정한다** (F01 · 2026-09-29). 처음엔 늘 dense 로 대조해서
`bm25`·`sparse_vec` 단독(질의 벡터 `[]`)이 `문서 N ≠ 질의 0` 으로 **첫 질의부터 섰다.**
  · `dense`   — 전부 대조한다 (digest · precision · dimension · embedder_id)
  · `sparse`  — learned sparse 질의. 같은 모델이어야 하므로 digest·precision·embedder 는 대조하고
                **dimension 만 해당 없음**으로 남긴다
  · `lexical` — BM25. 질의가 임베딩 공간에 들어가지 않는다 — 대조할 공간이 없다는 사실을 진단에 남긴다
"""

from __future__ import annotations

from typing import Any, Callable

from rag.retrievers.base import RetrieverBase
from rag.schema.embedding import EmbeddingResult
from rag.schema.retrieval import RetrievalResult

QUERY_SPACES = ("dense", "sparse", "lexical")
_EMBED_FIELDS = ("model_digest", "precision", "dimension", "embedder_id")


class CompatibilityGuard(RetrieverBase):
    """조립된 체인의 **바깥**. `guarded` 가 진짜 체인이다 — `wiring.chain_of` 는 이걸 벗기고 본다."""

    retriever_id = "compat_guard"

    def __init__(self, guarded: RetrieverBase, doc_meta: list[EmbeddingResult],
                 query_meta: Callable[[int | None], dict[str, Any]] | None, *,
                 query_space: str = "dense"):
        if query_space not in QUERY_SPACES:
            raise ValueError(f"query_space={query_space!r} — {QUERY_SPACES} 중 하나")
        if query_meta is None and query_space != "lexical":
            raise ValueError(f"query_space={query_space} 는 질의 임베더 메타가 있어야 대조할 수 있다")
        self.query_space = query_space
        self.guarded = guarded
        self._doc_meta = doc_meta
        self._query_meta = query_meta          # dim → 질의 메타 (임베더의 digest·precision·id)
        self._diag: dict[str, Any] | None = None   # None = 아직 안 검사했다

    @property
    def representation(self) -> str:          # `describe()` 가 읽는다
        return self.guarded.representation

    @property
    def checked(self) -> bool:
        return self._diag is not None

    def search(self, query_vector: list[float], top_k: int, config: dict[str, Any]) -> RetrievalResult:
        if self._diag is None:
            # 🔴 실패면 여기서 예외 — 아래 `guarded.search` 에 도달하지 않는다
            self._diag = self._check(query_vector)
        cfg = {**config, "diagnostics": {**(config.get("diagnostics") or {}), **self._diag}}
        return self.guarded.search(query_vector, top_k, cfg)

    def _check(self, query_vector: list[float]) -> dict[str, Any]:
        if self.query_space == "lexical":
            # 🔴 **"검사했다" 가 아니다** — 벡터 공간 대조가 뜻이 없다는 것이다. 토크나이저·코퍼스 대조를
            # 한 것처럼 보이지 않게 `False` + 사유로 남긴다 (리뷰 · 2026-09-30)
            return {"compatibility_checked": False, "compatibility_space": "lexical",
                    "compatibility_reason": "BM25 — 질의가 임베딩 공간에 들어가지 않는다. 벡터 호환 대조 해당 없음",
                    "compatibility_unchecked": [],
                    "compatibility_not_applicable": list(_EMBED_FIELDS)}
        if self.query_space == "sparse":
            d = self.check_compatible(self._doc_meta, self._query_meta(None),
                                      not_applicable=("dimension",))
        else:
            d = self.check_compatible(self._doc_meta, self._query_meta(len(query_vector)))
        return {**d, "compatibility_space": self.query_space}


__all__ = ["CompatibilityGuard"]
