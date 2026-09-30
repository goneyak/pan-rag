"""메타데이터 필터를 **실제로 거는** 자리. 스키마에 자리는 있었고 코드가 없었다.

    질의 → FilterResolver → {축: [값]} → 이 래퍼가 후보를 줄이거나 벌점을 준다

🔴 **필터는 리랭커보다 위험하다.** 리랭커가 틀리면 후보 안에서 순서만 흔들린다.
필터가 틀리면 **정답이 후보에서 사라진다.** 그래서 두 모드를 둔다.

    hard   축 값이 안 맞는 후보를 **버린다.**   확신할 때만
    soft   버리지 않고 **순위에 벌점**을 준다.  애매할 때

▲ **soft 는 점수가 아니라 순위에 건다.** 검색기마다 점수 범위가 다르다
(dense cosine 0.4~0.7 · RRF 0.03 · cross-encoder logit −10~10). 점수에 걸면
검색기를 바꿀 때마다 벌점 크기를 다시 정해야 한다 — RRF 와 같은 이유로 순위를 쓴다.

▲ **후보를 넉넉히 받아 걸러낸다.** 필터 뒤에 top_k 가 남아야 하므로 base 에서
`overfetch` 배만큼 받는다. 코퍼스가 1,898청크라 전수도 싸지만, 커지면 여기가 병목이 된다 —
그때는 색인 층에서 필터를 걸어야 한다(`IndexedChunk` 의 파티션 키가 그 자리다).
"""
from __future__ import annotations

from typing import Any

from rag.pipeline.runner import axis_value
from rag.query.base import FilterPlan
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class FilteredRetriever(RetrieverBase):
    retriever_id = "filtered"
    version = "1"

    def __init__(self, base: RetrieverBase, resolver, chunks_by_id: dict,
                 mode: str | None = None, soft_penalty: int = 50,
                 overfetch: int = 20) -> None:
        """`mode` 를 주면 설정의 축별 mode 를 **덮어쓴다** — A/B 로 hard/soft 를 비교하려고.

        `soft_penalty` 는 **순위 칸수**다. 50 이면 "안 맞는 후보를 50등 뒤로 민다".
        `[실측]` gold 15/17 이 top-70 안이라 50 은 맞는 후보를 확실히 앞세우면서
        안 맞는 후보도 완전히 죽이지는 않는 값이다.
        """
        if mode not in (None, "hard", "soft"):
            raise ValueError(f"mode 는 hard|soft|None 이다 — {mode}")
        self.base = base
        self.resolver = resolver
        self.chunks = chunks_by_id
        self.mode = mode
        self.soft_penalty = soft_penalty
        self.overfetch = overfetch
        self.representation = base.representation

    def _field(self, chunk_id: str, field: str) -> Any:
        # 🔴 **축 값은 `axis_value` 로 꺼낸다** (P-066 · P0-7a). 전엔 `getattr` 만 써서 `facets` 에만 있는 축
        # (새 코퍼스의 `model` 등)이 전부 `None` → hard 필터에서 **통째로 탈락**했다. `axis_value` 자신의
        # docstring 이 경고하던 바로 그 구멍이 여기 남아 있었다 — facets 가 정본, 1급 필드는 별명이다
        c = self.chunks.get(chunk_id)
        return axis_value(c, field) if c else None

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        qt = config.get("query_text", "")
        if not qt:
            raise ValueError("필터는 config['query_text'] 를 요구한다")

        plan: FilterPlan = self.resolver.resolve(qt)
        if not plan.filters:
            # 🔴 단서 없음 → **아무것도 하지 않는다.** 추측해서 걸면 정답이 사라진다.
            # 그 사실을 결과에 남긴다 — "안 걸었다" 와 "걸었는데 전부 통과" 는 다르다
            res = self.base.search(query_vector, top_k, config)
            res.resolved_filters = {"_applied": False, "_reason": "질의에 축 단서 없음",
                                    "_soft_penalty": self.soft_penalty,
                                    "_overfetch": self.overfetch}
            return res

        k = min(int(top_k) * self.overfetch, 100000)
        cand = self.base.search(query_vector, k, config)

        def matches(cid: str) -> bool:
            """모든 축을 만족해야 한다(AND). 값이 없는 청크는 **불일치**로 본다 —
            None 을 통과시키면 메타데이터 미설정 청크가 필터를 뚫는다."""
            for f in plan.filters:
                if self._field(cid, f.field) not in f.values:
                    return False
            return True

        eff = self.mode or plan.filters[0].mode
        kept: list[tuple[int, RetrievalHit, bool]] = []
        for h in cand.hits:
            ok = matches(h.chunk_id)
            if eff == "hard" and not ok:
                continue
            kept.append((h.rank + (0 if ok else self.soft_penalty), h, ok))
        kept.sort(key=lambda t: t[0])

        hits = []
        for rank, (_, src, ok) in enumerate(kept[:int(top_k)], start=1):
            hits.append(RetrievalHit(
                rank=rank, chunk_id=src.chunk_id, score=src.score,
                score_breakdown={**src.score_breakdown,
                                 "prefilter_rank": float(src.rank),
                                 "filter_match": 1.0 if ok else 0.0},
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))

        res = RetrievalResult(
            query_id=cand.query_id, experiment_id=cand.experiment_id, run_id=cand.run_id,
            query_text=qt, hits=hits,
            retriever_id=f"{self.retriever_id}({self.base.retriever_id})",
            retriever_version=self.version, representation=self.representation,
            metric=f"{cand.metric}+filter_{eff}",
            stage_counts=dict(cand.stage_counts),
            diagnostics=cand.diagnostics,
        )
        # ★ 버린 후보를 남긴다 — 판본 오선택 오답(G-15)의 원인을 여기서만 짚을 수 있다
        # 🔴 `soft_penalty` 는 **앞 코퍼스 골든셋에서 나온 값**이다("gold 15/17 이 top-70 안").
        # 생성자 기본값이라 배선이 안 넘기면 조용히 상속되는데, 전에는 **런 기록에 안 남아서**
        # 어떤 벌점으로 돈 결과인지 사후에 알 수 없었다 `[실측 2026-09-17]`
        res.resolved_filters = {**plan.as_dict(), "_applied": True, "_mode": eff,
                                "_candidates_in": len(cand.hits), "_kept": len(kept),
                                "_soft_penalty": self.soft_penalty,
                                "_overfetch": self.overfetch}
        return res
