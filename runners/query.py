"""검색 CLI — **질문으로 증거를 찾는다.** 답변 생성은 하지 않는다.

```
./run.sh query "2026년 소비자물가 전망은?" --recipe mgmt-slides-v1
./run.sh query "..." --recipe mgmt-slides-v1 --top-k 3        # 준 축만 덮는다
```

🔴 **질의 문자열을 직접 조작하지 않는다.** 반드시 `embedder.embed_query()` 를 탄다 —
prefix 정책이 모델마다 반대라(bge-m3 금지 · E5 필수) 여기서 손으로 붙이면
**색인과 질의가 어긋난 채 조용히 나빠진다**(D-023).

🔴 **구성은 recipe 하나에서 온다** (P0-2 2e). 전엔 이 러너가 셋을 스스로 정했다 —
`TOP_K=5`(위치 인자) · 모델·청커 축(env) · **검색기를 `DenseExactRetriever` 로 고정**.
recipe 가 hybrid·리랭커를 선언해도 이 러너만 dense 로 찾았다. 이제 `eval_run` 과 **같은
조립**(`load_index` → `build_retriever` → `QueryPipeline`)을 탄다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from eval_run import _corpus_documents, load_retrieval_population                         # noqa: E402
from rag.indexes.population import POPULATION_POLICIES, LEXICAL_POPULATION
from rag.pipeline import QueryPipeline                            # noqa: E402
from rag.retrievers import IncompatibleArtifact  # noqa: E402
from rag.context.citation import format_location                    # noqa: E402  위치 표시는 렌더러 한 곳 (P-064 ⑦)
from wiring import (require_sparse_support, build_planner, build_embedder, build_retriever, describe,    # noqa: E402
                    resolve_recipe)


def main() -> None:
    ap = argparse.ArgumentParser(description="검색만 — 답변 생성 없음")
    ap.add_argument("query", help="질문")
    ap.add_argument("--recipe", required=True, help="recipe id 또는 경로")
    # 알고리즘 인자 — **default=None**. 준 것만 recipe 를 덮는다
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--index-run", default=None)
    ap.add_argument("--parsed-dir", default=None, type=Path)
    ap.add_argument("--population-policy", default=None, choices=POPULATION_POLICIES)
    ap.add_argument("--retriever", default=None, choices=["dense", "bm25", "hybrid", "sparse_vec", "hybrid_sparse"])
    a = ap.parse_args()

    r = resolve_recipe(a.recipe, runner="query",
                       overrides={"top_k": a.top_k, "index_run": a.index_run,
                                  "population_policy": a.population_policy, "retriever": a.retriever},
                       runtime={"query": a.query,
                                "parsed_dir": str(a.parsed_dir.resolve()) if a.parsed_dir is not None else None})
    spec, search = r.pipeline_for("query"), r.search_config()

    # 🔴 색인을 **recipe 로** 읽는다 — 청크 재생성 · build_hash · input_hash 대조가 여기서 걸린다
    require_sparse_support(spec, "query")
    if a.parsed_dir is not None and r.population_policy != LEXICAL_POPULATION:
        ap.error("--parsed-dir requires lexical population")
    from _corpus import documents
    editions = documents(parsed_dir=a.parsed_dir) if a.parsed_dir is not None else _corpus_documents()
    V, meta, by_id, _ = load_retrieval_population(editions, r, parsed_dir=a.parsed_dir)
    emb = build_embedder(spec) if spec.needs_dense_query() or spec.needs_sparse_query() else None
    retr = build_retriever(spec, V, meta, by_id, embedder=emb, search_config=search,
                           population_policy=r.population_policy)

    def embed_query(text: str) -> list[float]:
        if emb is None:
            raise RuntimeError("lexical query must not request an embedding")
        return emb.embed_query(text, search)     # 호환 검사는 검색기 경계가 한다 (`wiring.guard`)

    pipe = QueryPipeline(spec, root=ROOT, planner=build_planner(r), build_retriever=lambda _s: retr,
                         embed_query=embed_query, chunks_by_id=by_id, search_config=search)
    try:
        tr = pipe.run(a.query, run_id="query")
    except IncompatibleArtifact as e:
        print(f"🔴 FAIL — {e}")
        sys.exit(1)

    # ── 출력 ────────────────────────────────────────────────────────────
    print(f"\n■ {describe(spec, retr)}")
    print(f"■ 질의 {a.query!r} · population {r.population_policy} · top_k {spec.top_k}\n")
    for h in tr.hits[:spec.top_k]:
        c = by_id.get(h.chunk_id)
        path = " > ".join(c.section_path) if c and c.section_path else "(섹션 없음)"
        pages = (format_location(c.span.unit, c.span.page_start, c.span.page_end, c.span.external_ref, show_range=True)
                 if c else "?")
        lane = c.lane.value if c else "?"
        print(f"#{h.rank}  {h.score:.4f}   [{lane}] {pages}  {path}")
        print(f"      {(c.content if c else h.content_preview)[:110]!r}")
    print("\n  ▲ **답변 생성은 하지 않는다** — 근거를 찾아 보여주는 데까지다")


if __name__ == "__main__":
    main()
