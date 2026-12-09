"""층 8 — **근거를 찾아 답을 만든다.** 채점은 아직 안 한다.

```
./run.sh answer --recipe mgmt-slides-v1 --cases Q01,Q04     # 구성은 전부 recipe 에서 (P0-2)
./run.sh answer --recipe mgmt-slides-v1 --context-k 3       # 준 축만 덮는다 → 산출물 overrides 에 남는다
```

🔴 **`RAGKIT_*` 구성 환경변수를 주면 선다** (P0-2 2c). 검색 축은 `eval_run` 과 **같은 recipe** 에서
풀리고, `retrieval_hash` 가 같으면 같은 검색 구성이다. 생성 축(모델·프롬프트·temperature·
max_tokens·context 예산)도 recipe 의 `generation`·`config` 에서 온다.

🔴 **검색 구성을 여기서 다시 정하지 않는다.** `eval_run` 과 **같은 배선 정본**
(`wiring.build_retriever`)을 쓴다 — 두 곳이 갈라지면 "검색이 나빴나 생성이 나빴나" 를 못 가른다.
`[실측 2026-09-15]` 전환 전에는 이 파일만 `--mmr`·`--rewrite` 축이 없어 실제로 갈라져 있었다.

▲ **`judge_criteria` 를 생성기에 주지 않는다.** 거기엔 정답과 오답 후보가 적혀 있다.
주면 답을 맞히는 게 아니라 베끼는 것이 된다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry                                                  # noqa: E402
from rag.evaluation import load_selected_golden                                    # noqa: E402
from golden_selection import (add_golden_selection_args,          # noqa: E402
                              golden_selection_from_args)
import rag.generators                                                     # noqa: E402,F401
from rag.pipeline import QueryPipeline                                    # noqa: E402
from eval_run import EDITIONS, load_index                                 # noqa: E402
from wiring import (require_sparse_support, build_planner, build_embedder, build_retriever, describe,           # noqa: E402
                    resolve_recipe)


def main() -> None:
    ap = argparse.ArgumentParser(description="근거로 답을 만든다 (채점 없음)")
    # 🔴 **구성의 정본은 recipe 다** (P0-2 2c). 알고리즘 인자는 전부 `default=None` —
    # 전엔 기본값이 **hybrid · 리랭커 · soft 필터 · top_k 5** 로 recipe(dense·none·off·10)와 넷이
    # 달라, 인자 하나를 빠뜨리면 R4 가 아닌 것을 R4 라고 쟀다 (로그 v12). 옛 기본값으로 돈
    # 기록된 런은 없다(R3·R4 answer 둘 다 전부 명시) — 보존할 구성이 없어 **지운다**
    ap.add_argument("--recipe", required=True,
                    help="recipe id(`recipes/<id>.json`) 또는 경로. `generation` 층이 있어야 한다")
    ap.add_argument("--cases", default="", help="쉼표 구분. 안 주면 전 문항")
    ap.add_argument("--index-run", default=None, help="색인 접두어 override")
    # ▲ **`--top-k` 는 검색 수, `--context-k` 는 생성에 넣는 근거 수다.** 전엔 이 러너가
    # 둘을 같게 묶었다(top_k == context_k). 이제 recipe 가 둘 다 선언한다
    ap.add_argument("--top-k", type=int, default=None, help="검색 결과 수")
    ap.add_argument("--context-k", type=int, default=None, help="생성에 넣을 근거 수")
    ap.add_argument("--model", default=None, help="생성 모델 override (recipe generator_model)")
    ap.add_argument("--max-context-chars", type=int, default=None)
    # 🔴 프롬프트 **판본** 축 (D-045). `builtin` = 내장(`v3`) · 그 외 = 판본 파일 경로
    ap.add_argument("--prompt", default=None, help="builtin | variants/prompts/*.json")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    # 검색 축 — **`eval_run` 과 같은 이름·같은 순서 규약** (D-033). 기본값이 없다
    ap.add_argument("--retriever", default=None, choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--filter", default=None, choices=["off", "hard", "soft"])
    ap.add_argument("--filter-config", default=None)
    ap.add_argument("--soft-penalty", type=int, default=None)
    # 후보 풀 값 (P-071) — recipe 가 정본, 여기는 override 만
    ap.add_argument("--rrf-k", type=int, default=None)
    ap.add_argument("--dedup-overfetch", type=int, default=None)
    ap.add_argument("--filter-overfetch", type=int, default=None)
    ap.add_argument("--lane-overfetch", type=int, default=None)
    ap.add_argument("--rewrite", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--decompose", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--per-value-k", type=int, default=None)
    ap.add_argument("--mmr", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--mmr-lambda", type=float, default=None)
    ap.add_argument("--mmr-sim", default=None, choices=["content", "meta"])
    ap.add_argument("--candidate-k", type=int, default=None)
    # 🔴 **골든셋 파일명을 박지 않는다** — `cases.migrated.jsonl` 은 **앞 코퍼스** 이름이다.
    # `eval_run` 은 이미 인자로 받는데 여기만 하드코딩이라 **경로가 틀린 채로 0건**이었다
    # `[09-21 실측]`. 이름·기본값을 `eval_run` 과 맞춘다 — 갈라지면 두 층을 못 가른다
    add_golden_selection_args(ap)
    ap.add_argument("--out", default="runs/runs.answer.jsonl")
    a = ap.parse_args()
    from rag.contract.run_evidence import assert_new_run, publish_run, models_digest, inputs_record, runtime_record
    from rag.indexes.population import indexed_chunks
    out_path = ROOT / a.out
    assert_new_run(out_path, ".resolved.json")

    # ── 구성 — **recipe 하나에서 푼다** ─────────────────────────────────────
    # 🔴 **생성 여부는 구성이 아니라 실행 모드다** — `pipeline_for("answer")` 가 켠다.
    # recipe·override 에 없으므로 같은 recipe 면 eval·pipe_check 와 `resolved_hash` 가 **같다**
    GENERATOR_TIMEOUT = 180     # 결과가 아니라 기다림을 바꾼다 → runtime 에 기록
    resolved = resolve_recipe(a.recipe, runner="answer", overrides={
        "index_run": a.index_run, "top_k": a.top_k, "context_k": a.context_k,
        "generator_model": a.model, "max_context_chars": a.max_context_chars,
        "generation.prompt": a.prompt, "generation.temperature": a.temperature,
        "generation.max_tokens": a.max_tokens,
        "retriever": a.retriever, "reranker": a.reranker, "filter_mode": a.filter,
        "filter_config": a.filter_config, "soft_penalty": a.soft_penalty,
        "rrf_k": a.rrf_k, "dedup_overfetch": a.dedup_overfetch,
        "filter_overfetch": a.filter_overfetch, "lane_overfetch": a.lane_overfetch,
        "rewrite": a.rewrite, "decompose": a.decompose, "per_value_k": a.per_value_k,
        "mmr": a.mmr, "mmr_lambda": a.mmr_lambda, "mmr_sim": a.mmr_sim,
        "candidate_k": a.candidate_k},
        runtime={"cases": a.cases or None, "out": a.out, "generator_timeout": GENERATOR_TIMEOUT})
    if resolved.generation is None:
        raise SystemExit(f"🔴 recipe {resolved.recipe_id} 에 `generation` 층이 없다 — "
                         f"생성기·프롬프트·temperature·max_tokens 를 recipe 에 선언한다")
    spec, gcfg = resolved.pipeline_for("answer"), resolved.generation

    loaded = load_selected_golden(golden_selection_from_args(a))
    cases = loaded.cases
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if c.case_id in want]
        if {c.case_id for c in cases} != want:
            raise ValueError("requested answer cases missing from selected cohort")
    if not cases:
        raise ValueError("empty selected answer cohort")
    print(f"■ 골든셋 — 대상 {len(cases)}건")

    # 🔴 청커 축도 recipe 에서 — `load_index` 가 청크를 **재생성**해 본문을 붙이고
    # `input_hash` 로 artifact 와 대조한다(2b). env 를 안 읽는다
    require_sparse_support(spec, "answer")
    V, meta, by_id, _ = load_index(EDITIONS, resolved)
    SEARCH = resolved.search_config()
    print(f"■ 색인 — {resolved.index_run} · 표청커 {spec.table_chunker}"
          f" · 반복헤더 {spec.repeat_header} · {V.shape[0]}청크")

    # 🔴 색인과 같은 모델 (D-051) — recipe 의 embed_model
    emb = build_embedder(spec) if spec.needs_dense_query() or spec.needs_sparse_query() else None
    retr = build_retriever(spec, V, meta, by_id, embedder=emb, search_config=SEARCH)

    gen_cls = registry.get("generator", gcfg.generator)
    cap = gen_cls.capability()
    if not cap["available"]:
        print(f"🔴 생성기를 쓸 수 없다 — {cap['reason']}"); sys.exit(1)
    # 🔴 resolve 때 digest 대조를 통과한 **그 템플릿** — 사이에 바뀌었으면 여기서 선다
    tmpl = resolved.prompt_template()
    # 🔴 **생성자 기본값에 기대지 않는다** — temperature·max_tokens 를 전부 넘긴다.
    # 전엔 안 넘겨서 `databricks_chat.py` 기본값이 조용히 정본이었다


    # 🔴 §11 반출 관문이 읽는다. **없으면 관문이 생성을 막는다** — 그게 맞다.
    # 여기서 기본값을 만들어 끼우지 않는다: 선언은 코퍼스가 하고 kit 은 집행한다(§0)
    gov = None
    snap_path = ROOT / "corpus" / "snapshot.json"
    if snap_path.is_file():
        from rag.snapshot import load_snapshot
        gov = load_snapshot(snap_path).governance
    else:
        print("  ▲ **거버넌스 선언이 없다** — corpus/snapshot.json 이 없어서 "
              "§11 반출 관문이 생성을 막는다. `./run.sh snapshot` 을 먼저 돌린다")

    gen = gen_cls(model=spec.generator_model, max_context_chars=spec.max_context_chars,
                  prompt=tmpl, temperature=gcfg.temperature, max_tokens=gcfg.max_tokens,
                  timeout=GENERATOR_TIMEOUT, governance=gov)

    pipe = QueryPipeline(spec, root=ROOT, planner=build_planner(resolved), build_retriever=lambda _s: retr,
                         embed_query=lambda q: emb.embed_query(q, SEARCH),
                         chunks_by_id=by_id, search_config=SEARCH,
                         generator=gen, governance=gov)

    print(describe(spec, retr))
    print(f"■ 생성 — {spec.generator_model} · 검색 {spec.top_k} → 근거 {spec.context_k}개"
          f" · 상한 {spec.max_context_chars:,}자 · temperature {gcfg.temperature}"
          f" · max_tokens {gcfg.max_tokens} · 프롬프트 **{gen.prompt.id}** ({gcfg.prompt}"
          f" · {gcfg.prompt_digest[:19]})\n")

    provenance = {**resolved.to_artifact(), "prompt_id": gen.prompt.id,
                  "_runtime_evidence": runtime_record(), "_golden_sha256": loaded.golden_sha256,
                  "_selected_cases_sha256": models_digest(cases),
                  "_inputs": inputs_record(indexed_chunks(meta, by_id), V, meta),
                  "_requested_cases": [c.case_id for c in cases]}
    blocked_cases = []
    results = []
    for c in cases:
        tr = pipe.run(c.query, run_id=c.case_id)
        r = tr.answer_result
        if r is None:
            # 관문이 막았거나 생성을 안 탔다. **조용히 건너뛰지 않는다**
            blocked = [s.name for s in tr.spans if s.kind == "GUARDRAIL" and s.note]
            blocked_cases.append(c.case_id)
            print(f"🔴 {c.case_id} 생성 없음 — 관문 {blocked or '미상'}\n")
            continue
        results.append(r)
        mark = "🔴" if r.error else ("○" if r.abstained else "●")
        print(f"{mark} {c.case_id} [{c.type}] {c.query[:46]}")
        print(f"   정답: {(c.expected_answer or '')[:72]}")
        print(f"   생성: {r.answer[:200].replace(chr(10),' ') if r.answer else r.error}")
        if r.raw_meta.get("dropped") or r.raw_meta.get("truncated"):
            print(f"   ▲ 근거 조정 — 버림 {r.raw_meta.get('dropped')} · 자름 {r.raw_meta.get('truncated')}")
        print()

    provenance["_blocked_cases"] = blocked_cases
    publish_run(out_path, [r.model_dump(mode="json") for r in results], provenance, suffix=".resolved.json")
    print(f"→ {a.out} ({len(results)} sealed rows; {len(blocked_cases)} blocked)")


if __name__ == "__main__":
    main()
