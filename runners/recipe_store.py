"""층 10 — **Recipe Registry.** *"이 문서 유형엔 이 구성"* 을 쌓아 다음 프로젝트에 재사용한다.

**Recipe 가 `baseline.json` 과 다른 점** — baseline 은 *"지금 채택된 구성"* 하나이고
`regress` 가 읽는 기계 파일이다. Recipe 는 그 위에 **재사용에 필요한 것**을 얹는다:

  · `corpus`   무엇에 맞춘 것인가 — **재사용 키다**. 다른 코퍼스에 그대로 쓸 수 있는지 판단 근거
  · `evidence` 왜 이 구성인가 (D-번호)
  · `limits`   **무엇을 못 넘었나** — 재사용할 때 먼저 읽어야 한다
  · `transfer_notes` 옮길 때 무엇이 깨지나

🔴 **`baseline.json` 을 Recipe 의 파생으로 만들지 않았다.** 그러면 `regress` 가 읽는 자리를
건드려야 하고, 회귀 검사는 이 프로젝트에서 **가장 조용히 깨지면 안 되는 장치**다(D-048).
대신 **`--check` 가 둘을 대조한다** — 정본을 하나로 만드는 대신 **어긋남을 검사로 막는다**.

사용법
```
./run.sh recipes                 # 목록
./run.sh recipes --show <id>     # 상세 (limits 를 먼저 읽는다)
./run.sh recipes --check         # baseline·런 파일과 대조. 어긋나면 종료코드 1
```
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from _boot import ROOT                                            # noqa: F401,E402
DIR = ROOT / "recipes"
BASELINE = ROOT / "runs" / "baseline.json"


def load_all() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DIR.glob("*.json"))]


def table(rs: list[dict]) -> None:
    print(f"{'recipe_id':22s} {'상태':8s} {'통과':>4s} {'색인':9s} {'근거':>4s} {'한계':>4s} title")
    print("-" * 96)
    for r in rs:
        m = r.get("metrics") or {}
        print(f"{r['recipe_id']:22s} {r.get('status','?'):8s} {m.get('passed',0):4d} "
              f"{(r.get('index_run') or '—'):9s} {len(r.get('evidence') or []):4d} "
              f"{len(r.get('limits') or []):4d} {r.get('title','')}")
    print(f"\n  {len(rs)}개 · **`limits` 를 먼저 읽는다** — 그게 재사용 가능 여부를 정한다")


def show(r: dict) -> None:
    print("=" * 92)
    print(f"  {r['recipe_id']} · {r.get('status')} · {r.get('created')}")
    print(f"  {r.get('title','')}")
    print("=" * 92)
    c = r.get("corpus") or {}
    print(f"\n■ 무엇에 맞춘 것인가 (재사용 키)")
    print(f"  {c.get('domain')} · {c.get('lang')} · 문서 {c.get('documents')}개 · "
          f"청크 {c.get('chunks_indexed')}")
    for t in c.get("traits") or []:
        print(f"    · {t}")
    print(f"  출처: {c.get('source')}")

    print(f"\n■ 구성 — 색인 {r.get('index_run')} · label {r.get('label')}")
    cfg = r.get("config") or {}
    for k in ("retriever", "reranker", "filter_mode", "decompose", "embed_model",
              "table_chunker", "repeat_header", "candidate_k", "top_k", "generator_model"):
        if k in cfg:
            print(f"    {k:18s} {cfg[k]}")

    m = r.get("metrics") or {}
    am = r.get("answer_metrics") or {}
    print(f"\n■ 채택 시점 실측")
    print(f"    검색  통과 {m.get('passed')}/{m.get('cases')} · MRR {m.get('mrr')} · "
          f"Recall@5 {m.get('recall@5')} · All@10 {m.get('all@10')}")
    if am:
        print(f"    답변  judge {am.get('judge_pass')}/{am.get('cases')} · "
              f"인용 정밀도 {am.get('citation_precision')}")
        print(f"          ▲ {am.get('note')}")

    print(f"\n■ 🔴 한계 — **재사용 전에 읽는다**")
    for x in r.get("limits") or []:
        print(f"    🔴 {x}")

    print(f"\n■ 왜 이 구성인가")
    for x in r.get("evidence") or []:
        print(f"    · {x}")

    print(f"\n■ 다른 코퍼스로 옮길 때")
    for x in r.get("transfer_notes") or []:
        print(f"    ▲ {x}")

    print(f"\n■ 검증")
    for x in r.get("verify") or []:
        print(f"    $ {x}")
    print(f"    baseline: {r.get('baseline_ref')} · 런: {r.get('run_ref')}")


def check(rs: list[dict]) -> int:
    """Recipe 와 `baseline.json`·런 파일을 **대조한다.** 어긋나면 종료코드 1.

    🔴 정본을 하나로 합치는 대신 검사로 막는 자리다 — 무엇을 보는지 여기 다 적는다.
    """
    bad = 0
    print("■ 대조 검사")

    # 🔴 **채택본은 코퍼스당 1개다** `[09-27 정정]` — 전엔 **전역 1개**를 요구했다.
    # Recipe 는 *"이 문서 유형엔 이 구성"* 이므로 코퍼스가 다르면 채택본도 다르다.
    # 전역으로 세면 두 번째 코퍼스를 등록하는 순간 **검사가 영구 실패**한다 (C-4 와 같은 계열:
    # 식별자에 코퍼스 축이 없다). 묶는 키는 `corpus.corpus_version`, 없으면 recipe_id 다
    adopted = [r for r in rs if r.get("status") == "adopted"]
    by_corpus: dict[str, list[dict]] = {}
    for r in adopted:
        key = (r.get("corpus") or {}).get("corpus_version") or r["recipe_id"]
        by_corpus.setdefault(key, []).append(r)
    for key, group in by_corpus.items():
        if len(group) != 1:
            bad += 1
            print(f"  🔴 코퍼스 `{key}` 의 adopted Recipe 가 {len(group)}개다 — 1개여야 한다: "
                  f"{[g['recipe_id'] for g in group]}")

    for r in adopted:
        # ② 구성이 **자기 baseline** 과 같은가 — 🔴 전엔 전역 `runs/baseline.json` 하나와 댔다.
        # 그러면 다른 코퍼스의 Recipe 가 남의 기준선과 비교돼 **항상 어긋난다**
        bref = r.get("baseline_ref") or ""
        bpath = ROOT / bref if bref else None
        if not bpath or not bpath.exists():
            bad += 1
            print(f"  🔴 {r['recipe_id']} 의 baseline_ref 가 없다 — {bref or '(미지정)'}")
            print(f"     ▲ 그 코퍼스가 이 저장소에 없으면 **검증할 수 없다** — status 를 내린다")
            continue
        bl = json.loads(bpath.read_text(encoding="utf-8"))

        # ①  baseline 의 source 가 **살아 있는 경로**인가
        src = bl.get("source") or ""
        if src.startswith("/private/tmp") or src.startswith("/tmp"):
            bad += 1
            print(f"  🔴 {r['recipe_id']} baseline.source 가 **임시 경로**다 — {src}")
            print(f"     재부팅에 날아간다. `runs/` 의 런 파일로 고친다 (실측 2026-09-16)")
        elif src and not (ROOT / src).exists() and not pathlib.Path(src).exists():
            bad += 1
            print(f"  🔴 {r['recipe_id']} baseline.source 가 없는 파일이다 — {src}")
        else:
            print(f"  ● {r['recipe_id']} baseline.source 존재 — {src}")

        bspec = {k: v for k, v in bl["spec"].items() if not k.startswith("_")}
        rcfg = r.get("config") or {}
        diff = {k for k in set(bspec) | set(rcfg) if bspec.get(k) != rcfg.get(k)}
        if diff:
            bad += 1
            print(f"  🔴 {r['recipe_id']} config 가 baseline.spec 과 다르다 — {sorted(diff)}")
            for k in sorted(diff):
                print(f"       {k}: recipe={rcfg.get(k)!r} baseline={bspec.get(k)!r}")
        else:
            print(f"  ● {r['recipe_id']} config == baseline.spec ({len(rcfg)}키)")

        # ③ 지표가 같은가
        bm = bl["spec"].get("_metrics") or {}
        rm = r.get("metrics") or {}
        if bm.get("passed") != rm.get("passed"):
            bad += 1
            print(f"  🔴 통과 수 불일치 — recipe {rm.get('passed')} vs baseline {bm.get('passed')}")
        else:
            print(f"  ● 통과 수 일치 ({rm.get('passed')})")

        # ④ run_ref 가 실제로 있고 baseline.cases 와 같은 판정인가
        rr = r.get("run_ref")
        p = ROOT / rr if rr else None
        if not p or not p.exists():
            bad += 1
            print(f"  🔴 run_ref 가 없다 — {rr}")
        else:
            rows = {json.loads(l)["case_id"]: json.loads(l)
                    for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
            mism = [c for c, v in (bl.get("cases") or {}).items()
                    if (rows.get(c, {}).get("status")) != v.get("status")]
            if mism:
                bad += 1
                print(f"  🔴 run_ref 의 판정이 baseline.cases 와 다르다 — {len(mism)}건 {mism[:6]}")
            else:
                print(f"  ● run_ref 판정 == baseline.cases ({len(bl.get('cases') or {})}문항)")

    print(f"\n  {'✅ 어긋남 없음' if not bad else f'🔴 어긋남 {bad}건 — 고치기 전에는 재사용하지 않는다'}")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Recipe Registry — 목록·상세·대조 검사")
    ap.add_argument("--show", default="", help="recipe_id 상세")
    ap.add_argument("--check", action="store_true", help="baseline·런 파일과 대조")
    a = ap.parse_args()
    rs = load_all()
    if not rs:
        raise SystemExit(f"Recipe 가 없다 — {DIR.relative_to(ROOT)} 를 확인한다")
    if a.check:
        sys.exit(check(rs))
    if a.show:
        hit = [r for r in rs if r["recipe_id"] == a.show]
        if not hit:
            raise SystemExit(f"없는 recipe_id — {a.show} (있는 것: "
                             f"{', '.join(r['recipe_id'] for r in rs)})")
        show(hit[0])
    else:
        table(rs)


if __name__ == "__main__":
    main()
