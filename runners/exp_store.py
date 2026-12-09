"""층 9 — **Experiment Store.** 돌린 실험을 나중에 읽을 수 있게 보관한다.

🔴 **파생 색인이다. 새 정본이 아니다** (`knowledge/PLAN.md` §2).
정본은 `runs/runs.*.jsonl` + `.spec.json` 사이드카이고, 이 스크립트는 그것을 **스캔해서**
`runs/experiments.jsonl` 을 **생성**한다 — `log/INDEX.md` 가 생성물인 것과 같은 패턴.
정본을 둘로 만들면 어긋나고, 어긋나는 순간 둘 다 못 믿는다 (PLAN §7).

**왜 필요한가 — `[실측 2026-09-16]`**
  · 런 32판 중 **20판이 구성 미확정**이다. `.spec.json` 이 D-051 이후에만 있고
    실행 명령이 로그에 안 남았다. *"`rr_colbert` 가 무슨 구성이었지"* 를 **못 풀었다**
  · 채택 기준선(`baseline.json` 의 `source`)이 **`/private/tmp` scratchpad** 를 가리키고 있었다
  · `rr_colbert` 를 통과 **36** 으로 읽었다 — 실은 **76행 = 38문항 × 2회 append** 였다.
    HANDOFF 함정에 적혀 있던 것을 사람이 놓쳤다. **그래서 기계가 센다**

▲ **복원할 수 없는 것은 복원하지 않는다.** 사이드카 없는 런은 `config_known: false` 로 남긴다.
빈 칸을 그럴듯하게 메우면 다음 세션이 **사실로 읽는다** (루트 `CLAUDE.md §3`).

사용법
```
./run.sh exps                      # 표로 본다 (최신순)
./run.sh exps --build              # experiments.jsonl 을 다시 만든다
./run.sh exps --kind eval --known  # 구성이 확정된 eval 런만
./run.sh exps --board              # 리더보드 — 통과 수 순
```
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re

from _boot import ROOT                                            # noqa: F401,E402
LAB = ROOT / "runs"
OUT = LAB / "experiments.jsonl"

# `runs.<계열>.<이름>.jsonl` — 이름이 없는 것도 있다(`runs.eval.jsonl` = 초기 런)
RUN_RE = re.compile(r"^runs\.(?P<kind>[a-z]+)(?:\.(?P<name>.+))?\.jsonl$")

# 🔴 색인 런(`RAGKIT_INDEX_RUN`)을 **사이드카가 안 담는다**(실측 2026-09-16).
# 구성에서 **추론**하되 추론임을 `index_run_source` 로 표시한다.
# 규칙 정본은 `index_names.py` — **의존성이 없어 여기서 바로 import 한다**
# (처음엔 `wiring` 에서 지연 import 했는데 pydantic 때문에 **항상 실패**했고,
#  그래서 *"조합 없음"* 과 *"규칙 못 읽음"* 이 구분되지 않았다)
import sys as _sys
_sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from index_names import index_run_for, required_fields   # noqa: E402


def scan_one(path: pathlib.Path) -> dict:
    """런 파일 하나 → 레코드. **파일을 고치지 않는다.**"""
    m = RUN_RE.match(path.name)
    kind = m.group("kind") if m else "?"
    name = (m.group("name") if m else None) or "(무명)"

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 🔴 **append 파일이다. 마지막이 이긴다** (HANDOFF 함정).
    # 중복을 남겨두면 사람이 두 번 센다 — 실제로 그랬다
    last = {r.get("case_id"): r for r in rows if isinstance(r, dict) and "case_id" in r}
    dup = len(rows) - len(last)

    rec: dict = {
        "run_id": f"{kind}/{name}",
        "kind": kind,
        "path": str(path.relative_to(ROOT)),
        "mtime": datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes"),
        "rows": len(rows),
        "cases": len(last),
        # 🔴 **중복 행 수를 레코드에 남긴다.** 0 이 아니면 그 런을 손으로 셀 때 조심해야 한다
        "dup_rows": dup,
        "config_known": False,
        "config": None,
        "label": None,
        "index_run": None,
        "index_run_source": None,
        "metrics": None,
        # 우리가 **다시 센** 통과 수. 사이드카 값과 대조하면 계약 위반을 잡는다
        "passed_recomputed": sum(1 for r in last.values() if r.get("status") == "pass"),
    }

    sc = path.with_suffix(".jsonl.spec.json") if path.suffix == ".jsonl" else None
    sc = pathlib.Path(str(path) + ".spec.json")
    if sc.exists():
        d = json.loads(sc.read_text(encoding="utf-8"))
        cfg = {k: v for k, v in d.items() if not k.startswith("_")}
        rec["config_known"] = True
        rec["config"] = cfg
        rec["label"] = d.get("_label")
        rec["metrics"] = d.get("_metrics")
        rec["comparison_group"] = None
        if kind == "eval" and "_run_evidence" in d:
            from rag.contract.run_evidence import read_evaluation, comparison_key, object_digest
            try:
                _, verified = read_evaluation(path)
                rec["comparison_group"] = object_digest(comparison_key(verified))
            except (ValueError, OSError, KeyError, TypeError):
                rec["config_known"] = False
                rec["metrics"] = None
        if d.get("_resolved", {}).get("index_run"):
            rec["index_run"] = d["_resolved"]["index_run"]
            rec["index_run_source"] = "recorded"
            return rec
        # 🔴 **세 필드가 모두 명시돼 있을 때만 추론한다** (`[실측 2026-09-16]`).
        # 처음엔 없는 필드를 기본값으로 채웠는데, D-051 이전 런은 `table_chunker` 가 아예
        # 없어서 `record` 런이 **`block` 으로 채워지고 색인이 `R2` 로 나왔다** — 실제로는 `R2REC` 다.
        # **없는 값을 기본값으로 메우면 틀린 정보를 그럴듯하게 보여준다.**
        # 모르는 것은 모른다고 남긴다 (루트 `CLAUDE.md §3`)
        # 🔴 **무슨 필드가 필요한지는 청커가 정한다** — `block` 은 `repeat_header` 가
        # 변수가 아니다. 구분 안 하면 block 런 전부가 "헤더 필드 없음" 으로 미확정이 된다
        need = required_fields(cfg.get("table_chunker"))
        missing = [k for k in need if cfg.get(k) is None]
        if missing:
            rec["index_run_source"] = f"unknown(사이드카에 {'·'.join(missing)} 없음)"
        else:
            guess = index_run_for(cfg["embed_model"], cfg["table_chunker"],
                                  cfg.get("repeat_header"))
            if guess:
                rec["index_run"] = guess
                # **추론임을 명시한다** — 사이드카가 색인 런을 안 담기 때문이다
                rec["index_run_source"] = "inferred(embed_model+chunker+header)"
            else:
                rec["index_run_source"] = "unknown(규칙에 없는 조합)"
    return rec


def build() -> list[dict]:
    recs = [scan_one(p) for p in sorted(LAB.glob("runs.*.jsonl"))]
    recs.sort(key=lambda r: r["mtime"], reverse=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs


def load() -> list[dict]:
    """색인이 없으면 만든다 — 조회가 실패하는 대신."""
    if not OUT.exists():
        return build()
    return [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]


def table(recs: list[dict]) -> None:
    print(f"{'run_id':28s} {'시각':17s} {'행':>4s} {'문항':>4s} {'중복':>4s} "
          f"{'통과':>4s} {'색인':9s} {'label':34s}")
    print("-" * 118)
    for r in recs:
        m = r["metrics"] or {}
        sp = m.get("passed")
        # 🔴 사이드카 값과 재계산 값이 다르면 **표시한다** — 계약 위반이거나 채점 기준이 다른 것
        mark = "" if (sp is None or sp == r["passed_recomputed"]) else " ⚠"
        print(f"{r['run_id']:28s} {r['mtime']:17s} {r['rows']:4d} {r['cases']:4d} "
              f"{r['dup_rows'] or '':>4} {r['passed_recomputed']:4d}{mark} "
              f"{(r['index_run'] or '—'):9s} {(r['label'] or '🔴 구성 미확정'):34s}")
    known = sum(1 for r in recs if r["config_known"])
    dups = [r["run_id"] for r in recs if r["dup_rows"]]
    print(f"\n  {len(recs)}판 · 구성 확정 {known} · **미확정 {len(recs)-known}**"
          f"{' · 중복 행 있음: ' + ', '.join(dups) if dups else ''}")
    print("  ▲ 미확정은 **복원할 수 없다** — 사이드카가 D-051 이후에만 있다. 지어내지 않는다")
    print("  ▲ 색인 열은 **추론값**이다 — 사이드카가 `RAGKIT_INDEX_RUN` 을 안 담는다")


def board(recs: list[dict]) -> None:
    """리더보드 — **구성이 확정된 것만.** 미확정 런은 비교에 쓸 수 없다."""
    rs = [r for r in recs if r["config_known"] and r["kind"] == "eval" and r["metrics"] and r.get("comparison_group")]
    groups = {r["comparison_group"] for r in rs}
    if len(groups) > 1:
        print("Multiple incompatible comparison groups; no global leaderboard. Use compare on matched runs.")
        return
    print("Only verified, comparable run records; rebuild store after new runs.")
    rs.sort(key=lambda r: (-(r["metrics"].get("passed") or 0),
                           -(r["metrics"].get("mrr") or 0)))
    print(f"{'#':>2s} {'run_id':28s} {'통과':>4s} {'MRR':>7s} {'Recall@5':>9s} "
          f"{'All@10':>6s} {'label':34s}")
    print("-" * 96)
    for i, r in enumerate(rs, 1):
        m = r["metrics"]
        print(f"{i:2d} {r['run_id']:28s} {m.get('passed',0):4d} {m.get('mrr',0):7.4f} "
              f"{m.get('recall@5',0):9.4f} {m.get('all@10',0):6d} {r['label'] or '':34s}")
    print(f"\n  구성 확정 eval 런 {len(rs)}판만 순위에 넣었다 — "
          f"**미확정 런은 어느 구성인지 모르므로 비교 불가**")
    # 🔴 **여기가 오해가 나는 자리다.** `[실측 2026-09-16]` 1위(qwen3 31)는 **채택본이 아니다** —
    # paired bootstrap 이 `[+0,+3]` 으로 기준선(30)과 **못 가른다**(D-054).
    # 순위표는 "어느 구성이 있었나" 를 보는 것이고 **채택 판정이 아니다**(D-026).
    print("  🔴 **1위가 채택본이 아닐 수 있다.** dev 38 의 검출선은 `±3~5문항` —")
    print("     그보다 작은 차이는 순위가 무의미하다. 채택 판정은 `./run.sh compare` +")
    print("     case 단위 증거로 한다 (D-026 · D-054 · D-056). 채택본은 `runs/baseline.json`")


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment Store — 런 색인 생성·조회")
    ap.add_argument("--build", action="store_true", help="experiments.jsonl 을 다시 만든다")
    ap.add_argument("--kind", default="", help="계열 필터 (eval·answer·ascore·judge·guard)")
    ap.add_argument("--known", action="store_true", help="구성이 확정된 런만")
    ap.add_argument("--board", action="store_true", help="리더보드 (구성 확정 eval 런만)")
    a = ap.parse_args()

    recs = build() if a.build else ([scan_one(p) for p in sorted(LAB.glob("runs.*.jsonl"))] if a.board else load())
    if a.build:
        print(f"✅ 생성 — {OUT.relative_to(ROOT)} · {len(recs)}판\n")
    if a.kind:
        recs = [r for r in recs if r["kind"] == a.kind]
    if a.known:
        recs = [r for r in recs if r["config_known"]]

    board(recs) if a.board else table(recs)


if __name__ == "__main__":
    main()
