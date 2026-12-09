"""층 8 — **Experiment Runner.** 실험 한 스윕을 코드가 돌린다.

**무엇을 없애려고 만드나 (`[실측 2026-09-16]`)**
  · 환경변수 셋(`RAGKIT_INDEX_RUN`·`TABLE_CHUNKER`·`REPEAT_HEADER`)을 **손으로** 맞췄다.
    어긋나면 `load_index()` 가 벡터와 청크를 다른 기준으로 합쳐 **조용히 빈 색인**이 된다
  · 색인이 있는지 **사람이** 확인했다. 없으면 평가가 그냥 0점으로 나온다
  · 스윕 루프를 셸로 매번 새로 썼다 (`for rt in bm25 sparse_vec …`)
  · 돌린 뒤 Store 갱신을 잊으면 기록이 안 남는다

🔴 **계획이 기본이고 실행은 `--go` 다.** 프로젝트 규약이 *"런 하나가 끝날 때마다 멈춘다 —
다음 런은 사용자가 고른다"*(`CLAUDE.md` 실험규칙 2)이고, `--dry-run` 을 반드시 두라는 규약도
있다. **한 스윕이 한 결정**이므로 계획을 보여주고 승인받은 뒤 돈다.

스윕 정의 (`variants/sweeps/*.yaml`)
```yaml
name: EXP-CAND-001
question: "후보 수가 dense 1단 회수에 영향을 주나"   # Brief 게이트에서 정한 값
recipe: mgmt-slides-v1          # 🔴 필수 — 모든 점은 이 recipe + override 다 (P0-2 2d)
eval:   {golden: corpus/golden/cases.migrated.jsonl, min_status: approved, split: dev}
base:   {}                       # 모든 점에 공통 override
sweep:  {candidate_k: [50, 100]}
```

🔴 **P0-2 2d 이후** — 점마다 `resolve(recipe, override)` 로 `ResolvedRecipe` 를 만들고, `eval_run`
에 `--recipe` + **recipe 와 다른 축 전부**를 넘긴다(`rag.pipeline.sweep`). 모르는 키·eval 이
안 쓰는 키는 **실행 전에 선다.** 실행 뒤 사이드카의 `resolved_hash` 를 계획과 대조한다.
색인 이름은 **recipe 의 `index_run`** 이다 — 빌드 축(모델·청커·헤더)을 바꾸는 점은
`index_run` 도 같이 줘야 한다(안 주면 선다. `INDEX_RUNS` 는 제안만 한다).
**축은 하나만 둔다** — `CLAUDE.md` 실험규칙 1: 한 번에 한 레버. 둘 이상이면 경고한다.

사용법
```
./run.sh sweep variants/sweeps/EXP-X.yaml          # 계획만 (기본)
./run.sh sweep variants/sweeps/EXP-X.yaml --go     # 실행
```
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import subprocess
import sys

from _boot import ROOT                                            # noqa: F401,E402
BIN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BIN))
from index_names import index_run_for                      # noqa: E402
from rag.pipeline.sweep import (SweepError, embed_args, eval_args,   # noqa: E402
                                points, resolve_points)
from rag.pipeline.resolved import RecipeResolutionError         # noqa: E402
from wiring import LEGACY_ALGO_ENV, reject_legacy_env         # noqa: E402

# 의존성 묶음 — 리랭커는 torch 를 끌어온다(수 GB). **필요할 때만** 붙인다 (D-036)
# 🔴 프로젝트 모드 (2026-09-29) — 의존성은 `pyproject.toml`+`uv.lock` 이 정본. extras 만 고른다
BASE_DEPS = ["--extra", "pdf"]
HEAVY_DEPS = BASE_DEPS + ["--extra", "ml"]
UV = ["uv", "run", "--project", str(ROOT)]


def editions() -> list[str]:
    """판본(문서) 목록 — **`eval_run` 과 같은 정본 `_corpus.documents()`** (P-023).

    🔴 `[P0-2 2d 실측]` 전엔 `query_filters.yaml` 의 `edition` 축을 읽었다 — **앞 코퍼스의
    축 이름**이다. 이 코퍼스엔 그 축이 없어 `exp_run` 은 **한 번도 못 돌았다**(계보 0건).
    eval 이 읽는 목록과 다른 목록으로 "색인 있나" 를 재면 계획이 실행과 갈라진다.
    """
    from _corpus import documents
    return documents()


#: 색인을 **만든** 구성 — 이걸 바꾸는 점은 다른 색인을 읽어야 한다
BUILD_AXES = ("embed_model", "table_chunker", "repeat_header")


def index_dirs_missing(run: str, eds: list[str]) -> list[str]:
    """그 색인 런에서 **없는 판본**을 돌려준다. 비어야 정상이다."""
    return [e for e in eds
            if not (ROOT / "index" / f"{run}-{e}" / "embedding_results.jsonl").exists()]


def plan(spec: dict, eds: list[str]) -> list[dict]:
    """스윕 정의 → 점마다 계획 행. **검사는 전부 여기서 — 실행 전에 선다.**"""
    recipe = spec.get("recipe")
    if not recipe:
        raise SystemExit("🔴 스윕 정의에 `recipe` 가 없다 — 모든 점은 recipe + override 다 (P0-2)")
    try:
        pts = points(spec)
        resolved = resolve_points(recipe, pts)
        from rag.pipeline.support import validate_execution
        for rr in resolved:
            validate_execution(rr, "exp")
    except (SweepError, RecipeResolutionError, ValueError) as e:
        raise SystemExit(f"🔴 스윕 정의 거부 — {e}")
    name = spec.get("name") or "sweep"
    rows, seen = [], {}
    for p, r in zip(pts, resolved):
        # 🔴 빌드 축을 바꿨는데 색인을 안 바꿨으면 — recipe 의 색인은 다른 구성으로 만든 것이다
        moved = [k for k in BUILD_AXES if k in r.overrides]
        if moved and "index_run" not in r.overrides:
            hint = index_run_for(r.pipeline.embed_model, r.pipeline.table_chunker,
                                 r.pipeline.repeat_header)
            raise SystemExit(f"🔴 점 {p} 가 빌드 축 {moved} 를 바꿨는데 `index_run` 을 안 줬다 — "
                             f"recipe 의 색인({r.index_run})은 다른 구성으로 만든 것이다. "
                             f"catalog 제안: {hint or '(없음 — 새 이름을 정한다)'}")
        # 같은 구성 두 번 — 곱집합이 recipe 값과 겹치면 생긴다. 두 판이 같은 것을 잰다
        if r.resolved_hash in seen:
            raise SystemExit(f"🔴 점 {p} 와 {seen[r.resolved_hash]} 가 **같은 구성**이다 "
                             f"(resolved {r.resolved_hash[:12]}) — 한 판을 뺀다")
        seen[r.resolved_hash] = p
        out = ROOT / "runs" / f"runs.eval.{name}.{r.label()}.{r.resolved_hash[:8]}.jsonl"
        # 🔴 **있는 색인은 건드리지 않는다** `[2d 실측]` — R4 는 정정 레인(`-r2`) 하나만 담고
        # eval 은 없는 판본을 건너뛴다. 옛 규칙(없는 판본은 빌드)대로면 **frozen R4 접두어 아래에
        # 새 판본이 생겨 R4 결과가 바뀐다.** 판본이 **하나도 없는 새 색인**일 때만 빌드한다
        missing = index_dirs_missing(r.index_run, eds)
        fresh = len(missing) == len(eds)
        rows.append({
            "point": p, "resolved": r, "index_run": r.index_run,
            "missing_editions": missing if fresh else [],
            "absent_in_existing": [] if fresh else missing,
            "out": str(out.relative_to(ROOT)),
            # 🔴 **`eval_run` 의 `--out` 은 append 다** — 이미 있으면 옛 런 위에 쌓여 같은 case_id
            # 가 두 벌이 된다(D-026). 덮어쓰지 않고 거부한다. 이름에 해시가 있어 같은 파일 =
            # 같은 구성이다 — 그 구성은 이미 쟀다
            "out_exists": out.exists(),
        })
    return rows


def show_plan(name: str, recipe: str, rows: list[dict], eds: list[str],
              sweep_axes: list[str]) -> bool:
    print("=" * 96)
    print(f"  스윕 계획 — {name} · recipe {recipe} · {len(rows)}판 · 판본 {len(eds)}개")
    print("=" * 96)
    if len(sweep_axes) > 1:
        # `CLAUDE.md` 실험규칙 1 — 한 번에 한 레버. 막지는 않고 **표시한다**
        print(f"  ▲ **축이 {len(sweep_axes)}개다** ({', '.join(sweep_axes)}) — 규약은 *한 번에 한 레버*다.")
        print(f"     다음 Spec 과의 diff 가 한 곳이 아니면 원인을 못 가른다\n")
    ok = True
    for i, r in enumerate(rows, 1):
        rr = r["resolved"]
        lab = rr.label()
        if r["out_exists"]:
            ok = False
            print(f"  {i:2d}. 🔴 {lab:28s} 출력 파일이 **이미 있다** — {r['out']}")
            print(f"      같은 이름 = 같은 구성(해시 포함)이다. 이미 잰 구성이다 — 옛 런은 지우지 않는다")
            continue
        miss, absent = r["missing_editions"], r["absent_in_existing"]
        if absent:
            ok = False
            print(f"  {i:2d}. 🔴 partial index — missing requested documents {absent}; use a new index prefix")
            continue
        mark = "●" if not miss else "◐"
        state = (f"**새 색인 — {len(miss)}판본 빌드** {miss}" if miss else
                 "모든 판본 있음")
        print(f"  {i:2d}. {mark} {lab:28s} resolved {rr.resolved_hash[:12]} · 색인 {r['index_run']:9s} {state}")
        print(f"      override {rr.overrides or '없음 (recipe 그대로)'}")
        print(f"      → {r['out']}")
    print()
    need = sum(len(r["missing_editions"] or []) for r in rows)
    # ▲ 이 줄은 **범례**다 — 기호가 뭘 뜻하는지. 막힌 게 있는지는 다음 줄이 말한다
    print(f"  범례: ● 바로 평가 · ◐ 새 색인부터 만든다 (이번 스윕 총 {need}판본) · 🔴 막혔다")
    print("  " + ("✅ 막힌 구성 없음" if ok else
                  "🔴 **막힌 구성이 있다 — 실행하지 않는다.** 위 사유를 먼저 해소한다"))
    return ok


def run_cmd(cmd: list[str], env_extra: dict, tag: str, drop: tuple[str, ...] = ()) -> int:
    import os
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update({k: str(v) for k, v in env_extra.items()})
    print(f"     $ {' '.join(cmd[-6:])}   [{tag}]")
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        # 🔴 **출력을 걸러서 쌓지 않는다** — 실패 메시지까지 걸러지면
        # 빈 로그 + 종료코드 0 처럼 보인다 (HANDOFF 함정). 원문 꼬리를 그대로 낸다
        print(f"     🔴 실패 (exit {p.returncode}) — stderr 꼬리:")
        for line in (p.stderr or "").strip().splitlines()[-6:]:
            print(f"        {line}")
    return p.returncode


def execute(rows: list[dict], eds: list[str], meta: dict, recipe: str,
            invocation: list[str]) -> None:
    results = []
    for i, r in enumerate(rows, 1):
        rr, run = r["resolved"], r["index_run"]
        sp = rr.pipeline
        print(f"\n  ── {i}/{len(rows)} · {rr.label()} · 색인 {run} · resolved {rr.resolved_hash[:12]} ──")

        # ① 없는 판본을 **먼저 만든다.** 이게 "조용히 빈 색인" 을 원천 봉쇄한다
        # 🔴 **env 가 아니라 `--recipe` + 빌드 축 override** 다 (P0-2 2e) — 전엔 `RAGKIT_*` 로 흘렸다.
        # sparse 여부는 recipe 의 `embedding.representations` 가 정한다(전엔 모델 이름으로 추측)
        built = True
        for ed in (r["missing_editions"] or []):
            deps = HEAVY_DEPS if sp.embed_model.startswith("flag:") else BASE_DEPS
            args = UV + deps + ["python", "runners/embed_run.py"] + embed_args(rr, recipe, ed)
            if run_cmd(args, {}, f"색인 {ed}", drop=LEGACY_ALGO_ENV) != 0:
                print("     ⛔ 색인 실패 — 이 구성을 건너뛴다 (일부 색인으로 평가하지 않는다)")
                built = False
                break
        if not built:
            results.append({"out": r["out"], "status": "index_failed"})
            continue

        # ② 평가 — `--recipe` + recipe 와 다른 축 **전부** (`sweep.eval_args`)
        heavy = sp.reranker != "none" or sp.embed_model.startswith("flag:")
        deps = HEAVY_DEPS if heavy else BASE_DEPS
        args = (UV + deps + ["python", "runners/eval_run.py"] + eval_args(rr, recipe)
                + invocation + ["--out", r["out"]])
        # 🔴 **legacy env 를 떼고 부른다** — 사용자 셸에 남은 `RAGKIT_*` 가 있으면 eval 이 선다(맞다).
        # 스윕이 자기 구성을 env 로 새게 하지 않는다
        code = run_cmd(args, {}, "평가", drop=LEGACY_ALGO_ENV)

        # ③ 🔴 **계획한 구성 = 실행한 구성** 인지 사이드카로 대조한다 (2d 인수조건 7)
        side = ROOT / (r["out"] + ".spec.json")
        got = None
        if code == 0 and side.exists():
            got = (json.loads(side.read_text(encoding="utf-8")).get("_resolved") or {}).get("resolved_hash")
        same = got == rr.resolved_hash
        print(f"     {'✅' if same else '🔴'} resolved 계획 {rr.resolved_hash[:12]} · 실행 {(got or '없음')[:12]}")
        results.append({"out": r["out"], "status": "ok" if same else "hash_mismatch" if got else "failed",
                        "resolved_hash": rr.resolved_hash, "executed_hash": got})

    # ④ **스윕 계보를 남긴다** — *"이 런들이 한 실험이었다"* 는 기록.
    # 🔴 이게 없으면 런 파일만 남고 **어느 런들이 한 질문에 답하려던 것인지 사라진다.**
    # append-only — 지우지 않는다
    lin = ROOT / "runs" / "sweeps.jsonl"
    with lin.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "sweep": meta.get("name"),
            "question": meta.get("question"),
            "started": meta.get("started"),
            "recipe": recipe,
            "runs": [r["out"] for r in rows],
            "points": [r["point"] for r in rows],
            "overrides": [r["resolved"].overrides for r in rows],
            "resolved_hashes": [r["resolved"].resolved_hash for r in rows],
            "index_runs": [r["index_run"] for r in rows],
            "results": results,
        }, ensure_ascii=False) + "\n")
    print(f"\n  ── 계보 기록 — {lin.relative_to(ROOT)} ({len(rows)}판) ──")
    bad = [x for x in results if x["status"] != "ok"]
    if bad:
        print(f"  🔴 **{len(bad)}판이 계획대로 돌지 않았다** — {[b['out'] for b in bad]}")

    # ⑤ **Store 를 마지막에 한 번 갱신한다** — 잊을 수 없게 여기서 부른다
    print("  ── Store 갱신 ──")
    store = subprocess.run(UV + ["python", "runners/exp_store.py", "--build"], cwd=ROOT)
    if bad or store.returncode:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment Runner — 스윕 계획·실행")
    ap.add_argument("spec", type=pathlib.Path, help="스윕 정의 YAML")
    ap.add_argument("--go", action="store_true", help="실제로 돈다 (기본은 계획만)")
    a = ap.parse_args()
    # 🔴 입구에서 선다 — 아래 eval 호출은 env 를 떼고 부르므로, 여기서 안 막으면
    # 사용자가 준 `RAGKIT_*` 가 **조용히 무시된다**
    reject_legacy_env("exp_run")

    import yaml
    spec = yaml.safe_load(a.spec.read_text(encoding="utf-8")) or {}
    # 🔴 최상위 키도 검사한다 — `swep:` 같은 오타면 스윕이 통째로 **한 점**이 된다
    top_unknown = sorted(set(spec) - {"name", "question", "recipe", "eval", "base", "sweep"})
    if top_unknown:
        raise SystemExit(f"🔴 스윕 정의에 모르는 최상위 키 {top_unknown}")
    # 호출 인자(채점 대상) — 구성이 아니다. recipe·해시에 안 들어간다
    ev = dict(spec.get("eval") or {})
    ev_unknown = sorted(set(ev) - {"golden", "min_status", "split"})
    if ev_unknown:
        raise SystemExit(f"🔴 `eval:` 에 모르는 키 {ev_unknown} — golden · min_status · split 만 받는다")
    invocation = []
    for k, flag in (("golden", "--golden"), ("min_status", "--min-status"), ("split", "--split")):
        if ev.get(k):
            invocation += [flag, str(ev[k])]

    eds = editions()
    rows = plan(spec, eds)
    name = spec.get("name") or a.spec.stem
    ok = show_plan(name, spec["recipe"], rows, eds, list((spec.get("sweep") or {})))

    if not a.go:
        print("\n  ▲ 계획만 냈다. 돌리려면 `--go` 를 붙인다 — **한 스윕이 한 결정이다**")
        return
    if not ok:
        raise SystemExit(1)
    # 시각은 **실행 시점**을 남긴다 — 스윕 정의 파일의 날짜가 아니다
    import datetime
    meta = {"name": name, "question": spec.get("question"),
            "started": datetime.datetime.now().isoformat(timespec="minutes")}
    execute(rows, eds, meta, spec["recipe"], invocation)


if __name__ == "__main__":
    main()
