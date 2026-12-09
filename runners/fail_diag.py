"""실패 케이스를 **한 건씩 열어본다** — `eval_run` 이 답하지 못하는 "왜" 를 본다.

```
./run.sh diag --run runs/runs.eval.<런>.jsonl --golden <골든셋> --min-status <성숙도>
./run.sh diag --run <런> ... --cases Q39,V03 --preview 200     # 골라서 자세히
```

🔴 **구성을 이 러너가 정하지 않는다** (P0-2 2e). 진단할 런의 사이드카(`_resolved`)에서 그 런이
**실제로 쓴 구성**을 되살리고 해시를 대조한다(`wiring.resolve_from_run`). 전엔 `spec_from_args` +
argparse 기본값(dense·none·off·…) + env 로 **따로** 조립해서, 런과 다른 구성으로 진단할 수 있었다.

`runs.eval.jsonl` 에는 실패 케이스의 top-10 이 **없다** (`matched` 가 비어 있으니까).
그래서 여기서 재검색한다. 답하려는 것 셋:

  1. **검색기가 대신 무엇을 물어왔나** — top-10 을 실제로 본다
  2. **gold 청크는 색인 어디에 있고 몇 위인가** — 전체 순위를 낸다.
     `retrieval_miss`(순위 저 밖) 와 `low_rank`(경계 근처) 를 실제 숫자로 가른다
  3. 🔴 **`in_index=True` 의 근거가 진짜인가** — gold 를 품었다고 판정된 청크를
     눈으로 본다. `_grams(size=8)` 우연 일치면 여기서 드러난다
     (그러면 `not_in_index` 0건이 측정이 아니라 matcher 관대함의 결과다)
"""
from __future__ import annotations

import argparse
import pathlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation import load_selected_golden                     # noqa: E402
from golden_selection import (add_golden_selection_args,          # noqa: E402
                              golden_selection_from_args)
from rag.indexes.population import indexed_chunks, population_record
from rag.evaluation.retrieval import evidence_identity_matches, match_evidence                 # noqa: E402
from rag.context.citation import format_location                    # noqa: E402
from eval_run import EDITIONS, load_index                           # noqa: E402
from wiring import (require_sparse_support, build_dense, build_embedder, build_retriever, describe,     # noqa: E402
                    resolve_from_run)

# 🔴 실패 목록을 **박아두지 않는다.** 한 번 박았더니 판본 가드를 고친 뒤
# `wrong_version` 을 `low_rank` 로 찍는 낡은 라벨이 나왔다. 결과 파일에서 읽는다.
# ▲ 기본 런 파일도 두지 않는다 — `runs.eval.edfix.jsonl` 은 **앞 코퍼스** 이름이었다


def load_stages(path: pathlib.Path) -> dict[str, str]:
    """런 결과에서 case_id → failure_stage. **마지막 런이 이긴다** — append 파일이라
    같은 case_id 가 여러 번 나온다(HANDOFF 함정)."""
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("failure_stage"):
            out[r["case_id"]] = r["failure_stage"]
        else:
            out.pop(r["case_id"], None)          # 이 런에서 통과했으면 실패 목록에서 뺀다
    return out


def ev_label(e) -> str:
    """근거 한 줄 요약 — span 이냐 anchor 냐에 따라 보여줄 게 다르다."""
    # 골든 근거 위치도 렌더러로 — unit 을 보고 찍는다 (P-064 ⑦). 쪽 골든은 전과 같은 `p.N`
    loc = f"{e.edition or '?'} {format_location(e.locator.unit, e.locator.page_start, e.locator.page_end, e.locator.external_ref)}"
    if e.anchors:
        a = e.anchors[0]
        return f"{loc} {e.modality:8} anchor label={a.label!r} values={a.values}"
    txt = (e.evidence_text or "")[:60].replace("\n", " ")
    return f"{loc} {e.modality:8} span   {txt!r}"


def main() -> None:
    ap = argparse.ArgumentParser(description="실패 케이스 top-10 진단")
    add_golden_selection_args(ap)
    ap.add_argument("--cases", default="", help="쉼표 구분. 안 주면 실패 14건 전건")
    ap.add_argument("--preview", type=int, default=110, help="청크 본문 미리보기 길이")
    ap.add_argument("--run", required=True, help="진단할 eval 런 — 구성도 이 런에서 읽는다")
    ap.add_argument("--holders", type=int, default=3, help="근거 보유 청크를 몇 개까지 보일 것인가")
    a = ap.parse_args()

    stages = load_stages(ROOT / a.run)
    targets = a.cases.split(",") if a.cases else list(stages)

    loaded = load_selected_golden(golden_selection_from_args(a))
    cases = {c.case_id: c for c in loaded.cases}

    # 🔴 진단할 런이 **쓴 구성** — 해시까지 맞아야 진행한다
    r = resolve_from_run(ROOT / a.run, runner="diag")
    spec, SEARCH = r.pipeline_for("diag"), r.search_config()
    require_sparse_support(spec, "diag")
    print("▲ Raw-query ranking diagnostic; not a replay of planner/rewrite decisions.")
    V, meta, by_id, excluded = load_index(EDITIONS, r)
    indexed = indexed_chunks(meta, by_id)
    ex_ids = {e.get("chunk_id") for e in excluded}
    print(f"■ current candidate population: {population_record(indexed, by_id)}")
    print("▲ Current corrected matching/population rules; historical runs may differ.")
    print(f"■ 색인 {V.shape[0]}청크 · 제외 {len(excluded)}건 · 진단 대상 {len(targets)}건\n")

    # 🔴 색인과 같은 모델 (D-051) — 런이 쓴 recipe 의 embed_model
    emb = build_embedder(spec)
    dense = build_dense(V, meta, by_id, embedder=emb, search_config=SEARCH)   # 참조선도 경계 안이다

    # 🔴 **배선을 여기서 다시 쓰지 않는다** — `wiring.build_retriever` 가 정본이다.
    # 진단이 `eval_run` 과 다른 구성을 보면 그 진단은 무효다.
    #
    # ▲ 다만 진단은 `QueryPipeline` 을 **타지 않는다.** 파이프라인은 `top_k` 로 자르는데
    # 여기서는 gold 가 **몇 위인지**를 알아야 하므로 전체 순위가 필요하다.
    # 공유하는 것은 **조립**이고, 실행 방식은 다르다 — 그 사실을 여기 적어둔다
    retr = build_retriever(spec, V, meta, by_id, embedder=emb, search_config=SEARCH)

    print(describe(spec, retr) + f" · 판정 출처 {a.run}\n")

    chunks = list(by_id.values())
    for cid in targets:
        c = cases.get(cid)
        if c is None:
            print(f"── {cid}  ▲ 골든셋에 없다 (min_status 로 걸렸나)\n")
            continue

        stage = stages.get(cid, "?(이 런에서는 통과)")
        print("=" * 100)
        print(f"── {cid}  {c.type}  [{stage}]  gold {len(c.gold_evidence)}건")
        print(f"   질의: {c.query}")
        if c.intent:
            print(f"   intent: {c.intent}")

        # 전체 순위를 얻는다 — top-10 밖의 gold 가 몇 위인지 봐야 miss/low_rank 가 갈린다.
        # ▲ hybrid 는 `candidate_k` 로 후보를 자르므로 **전체 순위를 못 낸다.**
        # 그래서 두 개를 같이 낸다: 이 검색기의 순위 + dense 전체 순위(참조선)
        q = emb.embed_query(c.query, SEARCH)
        # ▲ 리랭커·필터가 붙으면 `candidate_k` 가 상한이라 **전체 순위를 못 낸다.**
        # 그래서 이 구성의 순위(자를 수 있음) + dense 전체 순위(참조선) 둘을 낸다
        full = retr.search(q, max(V.shape[0] if spec.reranker == "none" and spec.filter_mode == "off"
                                  else spec.candidate_k, spec.top_k),
                           {**SEARCH, "query_text": c.query})
        rank_of = {h.chunk_id: h.rank for h in full.hits}
        dense_full = dense.search(q, V.shape[0], {**SEARCH, "query_text": c.query})
        dense_rank = {h.chunk_id: h.rank for h in dense_full.hits}

        print(f"\n   [gold 근거와 그 색인 위치]")
        for e in c.gold_evidence:
            print(f"   · {e.evidence_id}  {ev_label(e)}")
            # 같은 판본 안에서 이 근거를 품은 청크를 전부 찾는다
            matches = [ch for ch in chunks
                       if evidence_identity_matches(e, document_id=ch.document_id, edition=ch.edition)
                       and match_evidence(e, ch.content)]
            holders = [ch for ch in matches if ch.chunk_id in indexed]
            absent = [ch for ch in matches if ch.chunk_id not in indexed]
            if absent:
                print(f"       non-indexed matching chunks: {len(absent)} (backend excluded: {sum(ch.chunk_id in ex_ids for ch in absent)})")
            if not holders:
                print("       No matching evidence in the indexed candidate population.")
                continue
            for ch in holders[:a.holders]:
                r = rank_of.get(ch.chunk_id)
                flag = " ⛔제외청크" if ch.chunk_id in ex_ids else ""
                by = match_evidence(e, ch.content)
                # 🔴 후보에서 아예 빠졌으면 `-` 다. **0위가 아니라 "못 들어왔다"** —
                # 리랭커로 고칠 수 있는 것(순위)과 없는 것(누락)을 여기서 가른다
                print(f"       색인 {ch.chunk_id}  lane={ch.lane.value:7} "
                      f"**순위 {r if r else '후보밖'}**  (dense 전체 {dense_rank.get(ch.chunk_id, '-')}위)"
                      f"  matched_by={by}{flag}")
                # 🔴 관대함 검증 — 무엇이 실제로 걸렸는지 본문을 보여준다
                print(f"          본문: {ch.content[:a.preview].replace(chr(10),' ')!r}")
            if len(holders) > a.holders:
                print(f"       … 그 근거를 품은 청크 총 {len(holders)}개 "
                      f"({a.holders}개만 표시) ← 많으면 matcher 가 느슨하다는 뜻")

        print(f"\n   [검색기가 대신 물어온 것 — top-{spec.top_k}]")
        for h in full.hits[:spec.top_k]:
            ch = by_id.get(h.chunk_id)
            print(f"    {h.rank:2}  {h.score:.4f}  {h.chunk_id:28} "
                  f"{(ch.lane.value if ch else '?'):7} {(ch.edition if ch else '?')}  "
                  f"{(ch.content[:a.preview] if ch else '').replace(chr(10),' ')!r}")
        print()


if __name__ == "__main__":
    main()
