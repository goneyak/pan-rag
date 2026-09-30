"""축 값마다 **자리를 배분한다** — 한 번 검색한 순위를 축별 통에 나눈다.

    "A 부터 B 까지 어떻게 달라졌어?"
        → 축 값 4개 추출 → **후보를 한 번 받아** 값별 통에 나눔 → 라운드로빈으로 합침

🔴 **이름이 오해를 준다. 이것은 진짜 fan-out 이 아니다.** `[정정 2026-09-16]`
예전 이 자리에 *"판본마다 따로 검색한다 · 각 검색이 색인의 1/5만 본다"* 라고 적혀 있었는데
**코드와 다르다** — `self.base.search(fetch)` 를 **한 번만** 부른다.

    진짜 fan-out   축 값마다 따로 검색 → 융합.  각 검색이 좁은 공간을 본다 → **pool 밖도 건진다**
    자리 배분(이것) 한 줄 순위를 통에 나눔.      **pool 안의 gold 에게만** 자리를 준다

⇒ 🔴 **`fetch` 가 건질 수 있는 것의 상한이다.** gold 가 `fetch` 밖 순위에 있으면
이 층으로는 **영영 못 건진다**(D-059 실측: gold 118~532위 · pool 100).
그때 필요한 것은 배분이 아니라 **pool 확대 또는 진짜 fan-out** 이다.

**필터와 무엇이 다른가** — 필터는 후보를 *집합으로* 좁힌다. 이 층은 **자리를 나눠준다** —
축 값마다 최소 몇 칸을 보장해 한 값이 상위를 독식하지 못하게 한다.

`[실측 2026-09-15]` 왜 필요한가 — 채택 구성에서 남은 실패 9건 중 **4건이 판본 2개 이상**을
요구한다(Q39 4판본 · V37 4 · Q45 2 · V20 2). Q39 의 gold 순위는 hybrid 에서
`[56, 42, 80, 64]` 였다 — **4개 다 후보 안에 있는데 전부 40~80위다.**
한 판본씩 찾으면 각 판본 안에서 상위가 된다.

🔴 **라운드로빈으로 합친다. RRF 를 쓰지 않는다.**
RRF 는 점수를 다시 섞어 *어느 판본에서 왔는지* 를 잃는다. 이 층의 목적은
**판본마다 자리를 보장하는 것**이라 순서대로 한 칸씩 주는 것이 맞다.
`All@k`(근거를 전부 회수했나)가 이 방식에서만 올라간다 — 4판본 × 1칸씩이면 top-4 에 4개가 다 든다.

▲ **판본이 1개거나 없으면 아무것도 하지 않는다.** 분해는 여러 값이 있을 때만 의미가 있다.
"""
from __future__ import annotations

from typing import Any

from rag.query.base import FilterPlan
from rag.pipeline.runner import axis_value
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult


class DecomposedRetriever(RetrieverBase):
    retriever_id = "decomposed"
    version = "1"

    def __init__(self, base: RetrieverBase, resolver, chunks_by_id: dict,
                 per_value_k: int | None = None, fetch: int = 300) -> None:
        """`per_value_k` 를 안 주면 `top_k // 값개수`(최소 2)로 자동 계산한다.

        `fetch` 는 base 에서 한 판본분을 채우려고 받아오는 후보 수다 —
        base 는 판본을 모르므로 **넉넉히 받아 이쪽에서 걸러야** 한다.
        ▲ 코퍼스가 커지면 여기가 병목이다. 그때는 색인 층에서 판본별로 갈라야 한다
        (`IndexedChunk` 의 파티션 키가 그 자리다).
        """
        self.base = base
        self.resolver = resolver
        self.chunks = chunks_by_id
        self.per_value_k = per_value_k
        self.fetch = fetch
        self.representation = base.representation

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        qt = config.get("query_text", "")
        if not qt:
            raise ValueError("분해는 config['query_text'] 를 요구한다")

        plan: FilterPlan = self.resolver.resolve(qt)
        vals = plan.filters[0].values if plan.filters else []
        field = plan.filters[0].field if plan.filters else None
        if len(vals) < 2:
            # 🔴 값이 1개 이하면 **분해하지 않는다.** 그 사실을 결과에 남긴다 —
            # "안 쪼갰다" 와 "쪼갰는데 효과 없다" 는 다른 판정이다
            res = self.base.search(query_vector, top_k, config)
            res.resolved_filters = {**res.resolved_filters,
                                    "_decomposed": False,
                                    "_reason": f"축 값 {len(vals)}개 — 분해할 것이 없다"}
            return res

        k = int(top_k)
        per = self.per_value_k or max(2, k // len(vals))
        pool = self.base.search(query_vector, min(self.fetch, 100000), config)

        # 판본별 통(bucket). base 는 판본을 모르므로 여기서 가른다
        buckets: dict[str, list[RetrievalHit]] = {v: [] for v in vals}
        for h in pool.hits:
            c = self.chunks.get(h.chunk_id)
            # 🔴 `facets` 가 정본이다 (P-011 · F04) — `getattr` 만 쓰면 facets 에만 있는 축은
            # 전부 None 이 되어 통이 비고, 배분이 **조용히** 원래 순위로 돌아간다
            v = axis_value(c, field) if c else None
            if v in buckets and len(buckets[v]) < per:
                buckets[v].append(h)

        # 🔴 라운드로빈 — 판본마다 한 칸씩. 순서는 값의 정렬 순서(재현 가능해야 한다)
        merged: list[RetrievalHit] = []
        for i in range(per):
            for v in vals:
                if i < len(buckets[v]):
                    merged.append(buckets[v][i])
        # 자리가 남으면 원래 순위로 채운다 — 분해가 못 채운 칸을 비우지 않는다
        seen = {h.chunk_id for h in merged}
        for h in pool.hits:
            if len(merged) >= k:
                break
            if h.chunk_id not in seen:
                merged.append(h); seen.add(h.chunk_id)

        hits = []
        for rank, src in enumerate(merged[:k], start=1):
            c = self.chunks.get(src.chunk_id)
            bv = axis_value(c, field) if c else None
            hits.append(RetrievalHit(
                rank=rank, chunk_id=src.chunk_id, score=src.score,
                # **어느 통에서 왔는지 남긴다** — 판본마다 자리를 받았는지 이걸로만 본다
                score_breakdown={**src.score_breakdown,
                                 "predecomp_rank": float(src.rank),
                                 "in_bucket": 1.0 if bv in buckets else 0.0},
                content_preview=src.content_preview, span=src.span, facets=src.facets,
            ))
        res = RetrievalResult(
            query_id=pool.query_id, experiment_id=pool.experiment_id, run_id=pool.run_id,
            query_text=qt, hits=hits,
            retriever_id=f"{self.retriever_id}({self.base.retriever_id})",
            retriever_version=self.version, representation=self.representation,
            metric=f"{pool.metric}+decomp{len(vals)}",
            stage_counts={**pool.stage_counts, "after_fuse": len(hits)},
            diagnostics=pool.diagnostics,
        )
        res.resolved_filters = {**plan.as_dict(), "_decomposed": True,
                                "_values": vals, "_per_value_k": per,
                                "_bucket_filled": {v: len(b) for v, b in buckets.items()}}
        return res
