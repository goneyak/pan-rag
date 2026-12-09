"""스윕 → 점마다 `ResolvedRecipe` (P0-2 2d). **키 하나도 조용히 버리지 않는다.**

🔴 **왜 생겼나 — `[drift inventory 2026-09-28]`.** `exp_run` 은 스윕 YAML 의 키 중
retriever·reranker·filter_mode·decompose·lane_filter(_lanes) 만 `eval_run` 에 넘겼다.
`candidate_k`·`top_k`·`mmr`·`dedup`·`soft_penalty` 를 적으면 **말없이 버려지고** 판마다
같은 구성이 돌았다 — 결과 파일 이름만 달라서 **다른 것을 잰 것처럼 보였다.**

## 규칙

    스윕 키 ─┬─ 모른다                          → 선다 (resolve 가 잡는다)
             ├─ 알지만 eval 스윕에 **안 쓰인다**   → 선다 (생성 축 등)
             └─ 쓰인다 → override → resolve() → eval 인자로 **전부** 넘긴다

"전부 넘긴다" 는 `eval_args()` 가 한 곳에서 만든다. 축 → 플래그 대응이 여기 하나뿐이라,
플래그가 없는 축은 `EVAL_FLAGS` 에 없고 → 두 번째 칸에서 선다. 버려질 자리가 없다.
"""
from __future__ import annotations

import itertools
from typing import Any

from rag.pipeline.resolved import ResolvedRecipe, resolve
from rag.indexes.population import LEXICAL_POPULATION

#: 🔴 **eval 스윕이 넘길 수 있는 축 → `eval_run` 플래그.** 여기 없는 축은 스윕할 수 없다.
#: bool 축은 `--x`/`--no-x`. `test_sweep.py` 가 이 플래그들이 `eval_run` 에 실제로 있는지 AST 로 대조한다
EVAL_FLAGS: dict[str, str] = {
    "index_run": "--index-run",
    "embed_model": "--embed-model", "table_chunker": "--table-chunker",
    "repeat_header": "--repeat-header",
    "retriever": "--retriever", "reranker": "--reranker", "candidate_k": "--candidate-k",
    "top_k": "--top-k", "filter_mode": "--filter", "filter_config": "--filter-config",
    "soft_penalty": "--soft-penalty", "rewrite": "--rewrite", "decompose": "--decompose",
    "per_value_k": "--per-value-k", "lane_filter": "--lane-filter",
    "lane_filter_lanes": "--lane-filter-lanes", "dedup": "--dedup", "mmr": "--mmr",
    "mmr_lambda": "--mmr-lambda", "mmr_sim": "--mmr-sim",
    # 후보 풀 값 — 전엔 부품 생성자 기본값에 숨어 있었다 (P-071 · 2026-09-29)
    "rrf_k": "--rrf-k", "dedup_overfetch": "--dedup-overfetch",
    "filter_overfetch": "--filter-overfetch", "lane_overfetch": "--lane-overfetch",
}
BOOL_AXES = {"rewrite", "decompose", "mmr"}


class SweepError(ValueError):
    """스윕 정의가 계약을 어겼다. **실행 전에** 터진다."""


def points(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """`base` + `sweep` → 점(override dict) 목록. 축이 여럿이면 곱집합이다.

    🔴 **여기서 키를 검사한다** — 곱집합을 만든 뒤가 아니라 전에. 모르는 키가 한 판에만
    섞여 있어도 스윕 전체가 선다(일부만 돌고 나머지가 조용히 빠지는 것보다 낫다).
    """
    base = dict(spec.get("base") or {})
    sweep = dict(spec.get("sweep") or {})
    for k, v in sweep.items():
        if not isinstance(v, list) or not v:
            raise SweepError(f"sweep.{k} 는 값 목록이어야 한다 — {v!r}")
    keys = set(base) | set(sweep)
    unsweepable = sorted(k for k in keys if k not in EVAL_FLAGS)
    if unsweepable:
        raise SweepError(
            f"eval 스윕에 쓸 수 없는 축 {unsweepable} — 모르는 축이거나 eval 이 안 쓰는 축"
            f"(생성 층 등)이다. **버리지 않고 선다.** 쓸 수 있는 축: {sorted(EVAL_FLAGS)}")
    if not sweep:
        return [base]
    names = list(sweep)
    return [{**base, **dict(zip(names, combo))}
            for combo in itertools.product(*(sweep[k] for k in names))]


def resolve_points(recipe: str, pts: list[dict[str, Any]]) -> list[ResolvedRecipe]:
    """점마다 `resolve()`. 스키마·값 검사는 resolver 가 한다 — 여기서 다시 하지 않는다."""
    resolved = [resolve(recipe, overrides=p, runtime={"run_mode": "exp"}) for p in pts]
    if any(r.population_policy == LEXICAL_POPULATION for r in resolved):
        raise SweepError("lexical population is not supported by sweep; use eval directly")
    return resolved


def eval_args(r: ResolvedRecipe, recipe: str) -> list[str]:
    """`ResolvedRecipe` → `eval_run` 인자. **recipe 와 다른 축(overrides)을 전부** 넘긴다.

    eval 쪽에서 같은 recipe + 같은 override 로 다시 resolve 하므로 **같은 resolved_hash**
    가 나와야 한다 — `exp_run` 이 실행 뒤 사이드카와 대조한다.
    """
    args = ["--recipe", recipe]
    for k, v in sorted(r.overrides.items()):
        flag = EVAL_FLAGS.get(k)
        if flag is None:            # points() 가 이미 막았다 — 여기 오면 계약 위반이다
            raise SweepError(f"override {k} 를 eval 에 넘길 플래그가 없다")
        if k in BOOL_AXES:
            args.append(flag if v else "--no-" + flag[2:])
        else:
            args += [flag, str(v)]
    return args


#: 색인 **빌드**에 넘기는 축 — `embed_run` 이 받는 override 플래그와 같다
BUILD_FLAGS = {k: EVAL_FLAGS[k] for k in ("index_run", "embed_model", "table_chunker",
                                          "repeat_header")}


def embed_args(r: ResolvedRecipe, recipe: str, doc: str) -> list[str]:
    """`ResolvedRecipe` → `embed_run` 인자. **빌드 축 override 만** 넘긴다 (P0-2 2e).

    전엔 `exp_run` 이 이 값들을 env(`RAGKIT_*`)로 흘렸다. 검색 축(retriever 등)은 색인을
    안 바꾸므로 넘기지 않는다 — 빌드 쪽 `build_hash` 는 그 축과 무관하다.
    """
    args = [doc, "--recipe", recipe]
    for k, v in sorted(r.overrides.items()):
        if k in BUILD_FLAGS:
            args += [BUILD_FLAGS[k], str(v)]
    return args
