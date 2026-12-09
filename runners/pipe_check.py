"""파이프라인 전환 **회귀 검사** — 리팩터링이 점수를 바꾸면 안 된다.

기존 `eval_run` 배선과 `QueryPipeline` 이 **같은 결과를 내는지** 문항별로 대조한다.
🔴 다른 게 나오면 전환하지 않는다. "더 나아졌다" 도 안 된다 — **같아야** 한다.

```
./run.sh pipe-check --recipe mgmt-slides-v1 --golden <골든셋> --min-status <성숙도>
```

🔴 **구성을 이 파일이 갖지 않는다** (P0-2 2c). 전엔 `hybrid + soft + bge_reranker_v2_m3` 가
여기 리터럴로 박혀 있어 **채택 recipe(dense·none·off)와 다른 구성을 검사**했다 — 검사가
통과해도 채택 구성에 대해선 아무것도 보증하지 않았다. 이제 recipe 를 받고, `eval_run` 과
같은 `retrieval_hash` 를 찍는다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation import load_selected_golden                           # noqa: E402
from golden_selection import (add_golden_selection_args,                  # noqa: E402
                              golden_selection_from_args)
from rag.pipeline import PipelineSpec, QueryPipeline                      # noqa: E402
from eval_run import EDITIONS, load_index                                 # noqa: E402
from wiring import (require_sparse_support, build_planner, build_embedder, build_retriever,                     # noqa: E402
                    resolve_recipe)


def main() -> None:
    # 🔴 **평가 모집단을 이 러너가 정하지 않는다** `[09-21 · C2]` — 앞 코퍼스 파일명과
    # `reviewed` 가 박혀 있어서 새 코퍼스에서 **대상 0건**이 됐다. 기본값을 두지 않는다
    ap = argparse.ArgumentParser(description="파이프라인 전환 회귀 검사")
    ap.add_argument("--recipe", required=True, help="recipe id 또는 경로")
    ap.add_argument("--index-run", default=None, help="색인 접두어 override")
    add_golden_selection_args(ap)
    a = ap.parse_args()
    # 🔴 **구성 override 를 안 연다** — 검사 대상은 recipe 그 자체다. 색인만 바꿀 수 있다
    resolved = resolve_recipe(a.recipe, runner="pipe_check",
                              overrides={"index_run": a.index_run}, runtime={})
    spec = resolved.pipeline_for("pipe_check")
    require_sparse_support(spec, "pipe_check")
    V, meta, by_id, _ = load_index(EDITIONS, resolved)
    SEARCH = resolved.search_config()
    emb = build_embedder(spec) if spec.needs_dense_query() or spec.needs_sparse_query() else None

    # 🔴 조립은 **`wiring` 하나**다. 전에는 이 파일이 자기 `build()` 를 따로 갖고 있었다 —
    # 검사용 복사본이 정본과 갈라지면 **검사가 통과해도 아무것도 보증하지 않는다**
    def build(sp: PipelineSpec):
        return build_retriever(sp, V, meta, by_id, embedder=emb, search_config=SEARCH)

    def legacy(sp: PipelineSpec, query: str) -> list[str]:
        """기존 방식 — 파이프라인 없이 검색기만 직접 부른다."""
        q = [] if sp.retriever == "bm25" else emb.embed_query(query, SEARCH)
        res = build(sp).search(q, sp.top_k, {**SEARCH, "query_text": query})
        return [h.chunk_id for h in res.hits]

    # ▲ `dedup` 이 켜진 recipe 면 두 경로가 다를 수 있다 — `legacy` 는 중복제거가 없다.
    # 그땐 **다르다고 찍힌다**(그게 맞다). 조건을 맞추려고 recipe 를 몰래 바꾸지 않는다
    pipe = QueryPipeline(spec, root=ROOT, planner=build_planner(resolved), build_retriever=build,
                         embed_query=lambda q: emb.embed_query(q, SEARCH),
                         chunks_by_id=by_id, search_config=SEARCH)
    cases = load_selected_golden(golden_selection_from_args(a)).cases
    same = diff = 0
    for c in cases:
        a = legacy(spec, c.query)
        b = pipe.run(c.query, run_id=c.case_id).result_ids
        if a == b:
            same += 1
        else:
            diff += 1
            print(f"🔴 {c.case_id} 다르다")
            print(f"   기존   {a[:5]}")
            print(f"   파이프 {b[:5]}")
    print(f"\n■ 동일 {same}/{len(cases)} · 다름 {diff}")
    print("  ▲ **같아야 한다.** 다르면 전환하지 않는다 — '더 나아졌다' 도 안 된다")
    if diff or not cases:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
