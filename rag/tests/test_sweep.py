"""스윕 → `ResolvedRecipe` (P0-2 2d). **키 하나도 조용히 버리지 않는다.**

🔴 회귀 대상 — `exp_run` 이 `candidate_k`·`mmr`·`top_k` 등을 eval 에 **안 넘겨** 판마다 같은
구성이 돌았다(drift inventory #4). 축마다 하나씩 "eval 인자까지 도달한다" 를 박는다.
"""
from __future__ import annotations

import ast

import pytest

from rag.paths import PROJECT_ROOT
from rag.pipeline.resolved import (GENERATION_PIPELINE_FIELDS, MODE_FIELDS,
                                   RecipeResolutionError, resolve)
from rag.pipeline.spec import PipelineSpec
from rag.pipeline.sweep import (BOOL_AXES, EVAL_FLAGS, SweepError, eval_args, points,
                                resolve_points)

R = "mgmt-slides-v1"
#: eval 에 플래그가 없어 **스윕 불가**로 둔 축 — 늘리려면 여기와 eval_run 을 같이 고친다
NOT_SWEEPABLE = {"validate_request", "check_injection"}


def _args_to_overrides(args: list[str]) -> dict:
    """`eval_args()` 결과를 다시 override 로 — eval_run 이 받는 것과 같은 해석."""
    by_flag = {v: k for k, v in EVAL_FLAGS.items()}
    out, i = {}, 2                                   # ["--recipe", R, ...]
    while i < len(args):
        f = args[i]
        if f.startswith("--no-") and ("--" + f[5:]) in by_flag:
            out[by_flag["--" + f[5:]]] = False; i += 1
        elif by_flag.get(f) in BOOL_AXES:
            out[by_flag[f]] = True; i += 1
        else:
            k = by_flag[f]
            v = args[i + 1]
            typ = type(getattr(PipelineSpec(), k, "")) if k != "index_run" else str
            out[k] = typ(v); i += 2
    return out


# ── 키 검사 — 실행 전에 선다 ────────────────────────────────────────────
def test_unknown_sweep_key_fails():
    with pytest.raises(SweepError, match="foo_bar"):
        points({"sweep": {"top_k": [5, 10], "foo_bar": [1, 2]}})


def test_unknown_base_key_fails():
    with pytest.raises(SweepError, match="rerankr"):
        points({"base": {"rerankr": "none"}, "sweep": {"top_k": [5]}})


@pytest.mark.parametrize("key", ["context_k", "max_context_chars", "generator_model",
                                 "generation.temperature", "generate"])
def test_known_but_not_applicable_to_eval_sweep_fails(key):
    """🔴 스키마엔 있지만 eval 이 안 쓰는 축 — 통과시키면 **판마다 같은 검색**이 돈다."""
    with pytest.raises(SweepError, match="쓸 수 없는 축"):
        points({"sweep": {key: [1, 2]}})


def test_empty_sweep_values_fail():
    with pytest.raises(SweepError):
        points({"sweep": {"top_k": []}})


# ── 축이 eval 인자까지 **도달한다** — 옛 사고의 회귀 ───────────────────
@pytest.mark.parametrize("key,value", [("candidate_k", 50), ("top_k", 20), ("mmr", True),
                                       ("mmr_lambda", 0.5), ("dedup", "exact"),
                                       ("soft_penalty", 10)])
def test_axis_reaches_eval_args(key, value):
    [r] = resolve_points(R, points({"sweep": {key: [value]}}))
    assert r.overrides == {key: value}
    args = eval_args(r, R)
    assert EVAL_FLAGS[key] in args                   # 버려지지 않았다
    # 그리고 eval 이 그 인자로 다시 풀면 **같은 해시** — 계획 = 실행
    again = resolve(R, overrides=_args_to_overrides(args))
    assert again.resolved_hash == r.resolved_hash


def test_bool_axis_can_be_turned_off():
    d = resolve(R, overrides={"mmr": True})
    assert "--mmr" in eval_args(d, R)
    # recipe 가 켠 것을 끌 때는 `--no-mmr` — 여기선 recipe 가 off 라 override 가 안 생긴다
    [r] = resolve_points(R, points({"sweep": {"mmr": [False]}}))
    assert r.overrides == {} and eval_args(r, R) == ["--recipe", R]


def test_value_equal_to_recipe_is_not_an_override():
    pts = points({"sweep": {"top_k": [10, 20]}})     # recipe top_k = 10
    a, b = resolve_points(R, pts)
    assert a.overrides == {} and b.overrides == {"top_k": 20}
    assert a.resolved_hash == resolve(R).resolved_hash


def test_same_point_same_hash():
    """🔴 인수조건 7 — 같은 점은 몇 번 풀어도 같은 해시."""
    p = points({"base": {"retriever": "hybrid"}, "sweep": {"candidate_k": [50]}})
    assert resolve_points(R, p)[0].resolved_hash == resolve_points(R, p)[0].resolved_hash


def test_bad_value_fails_at_resolve():
    with pytest.raises(RecipeResolutionError):
        resolve_points(R, points({"sweep": {"retriever": ["densee"]}}))


# ── 축 ↔ 플래그 대응이 실제와 맞다 ─────────────────────────────────────
def test_every_eval_flag_exists_in_eval_run():
    """`EVAL_FLAGS` 의 플래그가 `eval_run` argparse 에 **실제로** 있어야 한다 —
    없으면 eval 이 '모르는 인자' 로 죽거나(운 좋은 경우) 대응이 어긋난다."""
    tree = ast.parse((PROJECT_ROOT / "runners" / "eval_run.py").read_text(encoding="utf-8"))
    have = {n.args[0].value for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "add_argument"}
    assert set(EVAL_FLAGS.values()) <= have, set(EVAL_FLAGS.values()) - have


def test_every_retrieval_axis_is_sweepable_or_explicitly_not():
    """PipelineSpec 에 축이 늘면 여기가 먼저 깨진다 — 스윕 가능/불가를 **정하게** 한다."""
    retrieval = (set(PipelineSpec.model_fields) - set(GENERATION_PIPELINE_FIELDS)
                 - set(MODE_FIELDS))
    assert retrieval - NOT_SWEEPABLE == set(EVAL_FLAGS) - {"index_run"}
