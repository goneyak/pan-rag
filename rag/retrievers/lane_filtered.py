"""**lane 을 무조건 깎는다.** 질의와 무관하게 거는 유일한 필터 층이다.

🔴 **`FilteredRetriever` 와 왜 별개인가** — 저쪽은 `FilterResolver` 가 **질의에서 뽑은**
축만 건다(`"25년 11월"` → `edition=2025-11`). 단서가 없으면 아무것도 안 한다(그게 의도다).
lane 벌점에는 **질의 단서가 없다** — "figure 는 gold 가 거의 없다" 는 *코퍼스·색인의 성질*이고
질의가 무엇이든 참이다. 저쪽에 static axis 를 넣으면 코퍼스 질의 설정에 질의가 아닌 개념이 섞인다.

## 왜 필요한가 (`[trace 실측 2026-09-16]`)

    lane     색인 비중   gold 비중   실패 8건의 top-10 점유
    prose      38.8%      32.8%          45.0%
    table      12.1%      53.4%          11.2%
    figure     49.1%       6.9%          43.8%

**figure 가 색인 절반인데 gold 는 6.9%다.** 그리고 top-10 이 색인 비중을 그대로 반영한다
⇒ 검색이 *"색인에 많은 것"* 을 데려오고 그게 gold 분포와 정반대다.

## 두 모드 — 자리가 다르다 (D-033)

    exclude   후보를 **버린다** → 리랭커 **앞**. 리랭커가 비figure 후보만 보고 채점한다
    soft      순위에 **벌점**    → 리랭커 **뒤**. 리랭커 점수를 존중하며 뒤로 민다

🔴 **`exclude` 를 리랭커 뒤에 두면 아무 일도 안 난다** — 리랭커가 이미 top_k 를 냈고
거기서 figure 를 빼면 **자리가 비는 것**이지 표가 올라오지 않는다. 가설은 *"그 자리를 표가
채운다"* 이므로 반드시 리랭커 앞이어야 한다. 순서는 `PipelineSpec.stage_order()` 가 정한다.

▲ **후보를 넉넉히 받아 걸러낸다.** `FilteredRetriever` 와 같은 이유다 — 걸러낸 뒤 `top_k` 가
남아야 한다. figure 가 색인 49%라 `overfetch` 가 작으면 **표가 들어올 자리까지 같이 사라진다.**
"""
from __future__ import annotations

from typing import Any

from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class LaneFilteredRetriever(RetrieverBase):
    retriever_id = "lane_filtered"
    version = "1"

    def __init__(self, base: RetrieverBase, chunks_by_id: dict, *,
                 mode: str, lanes: tuple[str, ...] = ("figure",),
                 soft_penalty: int = 50, overfetch: int = 20) -> None:
        """`mode` 는 `soft` 또는 `exclude`. **`off` 는 여기 오지 않는다** — 배선이 안 감싼다.

        `lanes` 는 **깎을** lane 이다. 기본 `("figure",)` 는 이 코퍼스 실측이고,
        다른 코퍼스에서는 다시 재서 정한다 — 하드코딩하지 않는 이유다.
        """
        if mode not in ("soft", "exclude"):
            # 🔴 `off` 를 조용히 통과시키지 않는다 — 그러면 "껐는데 감싸져 있다" 가 되고
            # 체인 대조(`assert_wiring_matches_spec`)가 선언과 어긋난다
            raise ValueError(f"mode 는 soft|exclude 다 — {mode!r}")
        if not lanes:
            raise ValueError("lanes 가 비었다 — 깎을 대상이 없으면 이 층을 달지 않는다")
        self.base = base
        self.chunks = chunks_by_id
        self.mode = mode
        self.lanes = tuple(lanes)
        self.soft_penalty = soft_penalty
        self.overfetch = overfetch
        self.representation = base.representation

    def _lane(self, chunk_id: str) -> str | None:
        """청크의 lane. **없으면 `None`** — 기본값으로 메우지 않는다 (D-058 ④)."""
        c = self.chunks.get(chunk_id)
        if c is None:
            return None
        lane = getattr(c, "lane", None)
        # `Lane` 은 `str` Enum 이라 `.value` 가 있다. 문자열로 들어온 경우도 받는다
        return getattr(lane, "value", lane)

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        k = min(int(top_k) * self.overfetch, 100000)
        cand = self.base.search(query_vector, k, config)

        kept: list[tuple[int, RetrievalHit, bool]] = []
        n_unknown = 0
        for h in cand.hits:
            lane = self._lane(h.chunk_id)
            if lane is None:
                # 🔴 lane 을 모르는 청크는 **깎지 않는다.** 모르는 것을 벌하면
                # 메타데이터 결손이 성능 판정에 섞인다. 대신 건수를 남긴다
                n_unknown += 1
            hit_target = lane in self.lanes
            if self.mode == "exclude" and hit_target:
                continue
            kept.append((h.rank + (self.soft_penalty if hit_target else 0), h, hit_target))
        kept.sort(key=lambda t: t[0])

        hits = []
        for rank, (_, src, penalized) in enumerate(kept[:int(top_k)], start=1):
            hits.append(RetrievalHit(
                rank=rank, chunk_id=src.chunk_id, score=src.score,
                score_breakdown={**src.score_breakdown,
                                 "prefilter_rank": float(src.rank),
                                 "lane_penalized": 1.0 if penalized else 0.0},
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))

        res = RetrievalResult(
            query_id=cand.query_id, experiment_id=cand.experiment_id, run_id=cand.run_id,
            query_text=cand.query_text, hits=hits,
            retriever_id=f"{self.retriever_id}({self.base.retriever_id})",
            retriever_version=self.version, representation=self.representation,
            metric=f"{cand.metric}+lane_{self.mode}",
            stage_counts=dict(cand.stage_counts),
            diagnostics=cand.diagnostics,
        )
        # ★ 무엇을 얼마나 깎았는지 남긴다 — 효과가 가설대로 난 것인지 여기서만 짚을 수 있다
        res.resolved_filters = {
            "_lane_filter": self.mode, "_lanes": list(self.lanes),
            "_candidates_in": len(cand.hits), "_kept": len(kept),
            "_dropped": len(cand.hits) - len(kept),
            "_penalized": sum(1 for _, _, p in kept if p),
            # lane 결손은 **성능이 아니라 데이터 문제**다. 섞이지 않게 따로 센다
            "_lane_unknown": n_unknown,
        }
        return res
