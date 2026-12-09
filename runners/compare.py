"""두 런을 **문항 단위로 짝지어** 비교한다 — 총점 비교가 아니다.

```
./run.sh compare runs/runs.eval.edfix.jsonl runs/runs.eval.recall.jsonl -a 버그 -b 수정
```

**왜 총점을 안 보나** — 통과 수가 같아도 **다른 문항이 통과**할 수 있다. 그러면
"변화 없음" 이 아니라 "고친 만큼 깨뜨렸음" 이고, 둘은 전혀 다른 판정이다.
`fixed` 와 `regressed` 를 갈라야 그게 보인다 (D-026 · framework ⑦).

세 축으로 본다.

  1. **paired 판정**   unchanged_pass / fixed / regressed / unchanged_fail
  2. **실패 층 전이**  miss → low_rank 는 *개선 방향*이다. 통과 수는 그대로여도 진전이다
  3. **근거 회수 델타** Recall@k 변화 (D-030 ③). `doc-hit all` 유형은 여기서만 보인다

그리고 **차이가 표본 흔들림인지**를 paired bootstrap 으로 잰다. **세 축 전부에 건다.**
`[실측]` dev 38문항에서 통과 수 검출선은 `±3~5문항` — 그보다 작은 차이는 "못 가름" 이다.

🔴 **통과 수만 검정하면 정보를 버린다** (`[실측 2026-09-16]`). 통과는 문항당 **0/1** 이고
회수(`recall_at`)는 **0~1 연속값**이다. 연속값이 분산이 작으므로 **같은 표본에서도 회수 쪽이
먼저 갈릴 수 있다.** 실제로 그날 다섯 번 재서 통과 수로는 다섯 번 "못 가름" 이었는데
Recall@5 는 `+0.026 · +0.053 · −0.053` 으로 **일관되게** 움직였고, 그 판정을 못 하고 있었다.

▲ **세 축을 각각 95% 로 보면 다중 비교 문제가 생긴다** — 셋 중 하나가 우연히 유의할 확률은
5% 보다 높다. 그래서 **판정은 "몇 개가 유의한가" 가 아니라 여전히 case 단위 증거로 한다**(D-026).
세 축은 *어디서 움직였나* 를 보는 것이다.

🔴 **`runs.*.jsonl` 은 append 다.** 같은 case_id 가 여러 번 나오므로 **마지막 것이 이긴다**
(HANDOFF 함정). 그래서 파일 하나가 런 하나라고 가정하지 않는다.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

from _boot import ROOT                                            # noqa: F401,E402
KS = ("1", "3", "5", "10")


def load(path: pathlib.Path) -> dict[str, dict]:
    """case_id → 마지막 결과. append 파일이라 뒤가 이긴다."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["case_id"]] = r
    return out


def bootstrap_mean(pairs: list[tuple[float, float]], n_iter: int = 10000,
                   seed: int = 42) -> tuple[float, float, float]:
    """**평균** 차이(B−A)의 95% 구간. 연속값 지표(회수율)용.

    `bootstrap()` 과 같은 방식으로 **짝을 리샘플한다** — 같은 문항을 두 구성이 함께 풀었다.
    다른 점은 세는 것이 개수가 아니라 평균이라는 것뿐이고, **그래서 검출력이 다르다**:
    통과 수는 문항이 통과/실패로만 움직이는데 회수율은 0.5 만큼도 움직인다.

    seed 는 `bootstrap()` 과 같은 값을 쓴다 — **같은 리샘플에서 두 축을 보는 것이**
    "통과 수는 안 갈렸는데 회수는 갈렸다" 를 해석 가능하게 한다.
    """
    rnd = random.Random(seed)
    n = len(pairs)
    if not n:
        return 0.0, 0.0, 0.0
    diffs = []
    for _ in range(n_iter):
        s = [pairs[rnd.randrange(n)] for _ in range(n)]
        diffs.append(sum(b for _, b in s) / n - sum(a for a, _ in s) / n)
    diffs.sort()
    obs = sum(b for _, b in pairs) / n - sum(a for a, _ in pairs) / n
    return obs, diffs[int(n_iter * 0.025)], diffs[int(n_iter * 0.975)]


def bootstrap(pairs: list[tuple[bool, bool]], n_iter: int = 10000, seed: int = 42) -> tuple:
    """통과 수 차이(B−A)의 95% 구간. **문항을 짝으로 리샘플한다** — 같은 문항을 두 구성이
    함께 풀었으므로 독립 표본이 아니다. 짝을 깨면 분산을 과대추정한다."""
    rnd = random.Random(seed)
    n = len(pairs)
    if not n:
        return 0.0, 0.0, 0.0
    diffs = []
    for _ in range(n_iter):
        s = [pairs[rnd.randrange(n)] for _ in range(n)]
        diffs.append(sum(b for _, b in s) - sum(a for a, _ in s))
    diffs.sort()
    obs = sum(b for _, b in pairs) - sum(a for a, _ in pairs)
    return obs, diffs[int(n_iter * 0.025)], diffs[int(n_iter * 0.975)]


def main() -> None:
    ap = argparse.ArgumentParser(description="두 런의 A/B paired 비교")
    ap.add_argument("run_a", type=pathlib.Path)
    ap.add_argument("run_b", type=pathlib.Path)
    ap.add_argument("-a", "--label-a", default="A")
    ap.add_argument("-b", "--label-b", default="B")
    ap.add_argument("--k", default="5", choices=KS, help="어느 k 로 볼 것인가")
    ap.add_argument("--legacy-descriptive", action="store_true", help="unverified historical counts only; no statistical inference")
    a = ap.parse_args()

    if a.legacy_descriptive:
        A, B = load(a.run_a), load(a.run_b)
        print("UNVERIFIED historical descriptive counts; last row per ID, no inference")
        print(f"A: {len(A)} cases, B: {len(B)} cases, common: {len(set(A)&set(B))}")
        return
    from rag.contract.run_evidence import read_evaluation, require_comparable
    A, sa = read_evaluation(a.run_a)
    B, sb = read_evaluation(a.run_b)
    require_comparable(sa, sb)
    if set(A) != set(B) or not A:
        raise ValueError("paired comparison requires identical nonempty cohorts")
    print("A/B observed input match; runtime/model determinism not certified")
    print("Retrieval hashes:", sa["_resolved"]["retrieval_hash"], sb["_resolved"]["retrieval_hash"])
    if sa.get("_runtime_evidence") != sb.get("_runtime_evidence"):
        print("WARNING: runtime evidence differs; differences are not attributable to one axis")
    skipped_a = {cid for cid,row in A.items() if row["status"] == "skipped"}
    skipped_b = {cid for cid,row in B.items() if row["status"] == "skipped"}
    if skipped_a != skipped_b:
        raise ValueError("unscored cohort differs")
    common = sorted(set(A) - skipped_a)
    if not common:
        raise ValueError("no scorable paired cases")
    print(f"Unscored no-evidence cases excluded from paired statistics: {len(skipped_a)}")
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))

    print("=" * 78)
    print(f"  A/B paired — {a.label_a}({len(A)}) vs {a.label_b}({len(B)}) · 공통 {len(common)}문항")
    print("=" * 78)
    if only_a or only_b:
        # 🔴 조용히 버리지 않는다. 한쪽에만 있는 문항은 비교 자체를 편향시킨다
        print(f"  ▲ 한쪽에만 있는 문항 — {a.label_a}: {only_a or '없음'} · {a.label_b}: {only_b or '없음'}")
        print(f"     **비교에서 제외했다.** 골든셋이나 min_status 가 달랐다는 뜻이다\n")

    # ── 1. paired 판정 ──────────────────────────────────────────────────
    buckets = collections.defaultdict(list)
    for cid in common:
        pa, pb = A[cid]["status"] == "pass", B[cid]["status"] == "pass"
        key = ("unchanged_pass" if pa and pb else "regressed" if pa else
               "fixed" if pb else "unchanged_fail")
        buckets[key].append(cid)

    print("  ── 1. paired 판정 ──")
    for key, mark in (("fixed", "✅"), ("regressed", "🔴"),
                      ("unchanged_pass", "  "), ("unchanged_fail", "  ")):
        ids = buckets[key]
        print(f"  {mark} {key:16} {len(ids):2}건  {ids if len(ids) <= 12 else str(ids[:12]) + ' …'}")

    obs, lo, hi = bootstrap([(A[c]["status"] == "pass", B[c]["status"] == "pass") for c in common])
    verdict = "**가른다**" if (lo > 0 or hi < 0) else "**못 가른다** — 표본 흔들림 안"
    print(f"\n  통과 수 차이 {obs:+d}건 · paired bootstrap 95% [{lo:+d}, {hi:+d}] → {verdict}")

    # ── 2. 실패 층 전이 ─────────────────────────────────────────────────
    print("\n  ── 2. 실패 층 전이 (통과 수가 같아도 여기서 진전이 보인다) ──")
    trans = collections.Counter(
        (A[c].get("failure_stage") or "pass", B[c].get("failure_stage") or "pass")
        for c in common)
    for (fa, fb), n in sorted(trans.items(), key=lambda x: -x[1]):
        if fa == fb:
            continue
        mark = "✅" if fb == "pass" else "🔴" if fa == "pass" else "▲"
        ids = [c for c in common
               if (A[c].get("failure_stage") or "pass") == fa
               and (B[c].get("failure_stage") or "pass") == fb]
        print(f"  {mark} {fa:20} → {fb:20} {n:2}건  {ids}")

    # ── 3. 근거 회수 델타 ───────────────────────────────────────────────
    k = a.k
    has_recall = all(k in A[c].get("recall_at", {}) and k in B[c].get("recall_at", {}) for c in common)
    print(f"\n  ── 3. 근거 회수 델타 (Recall@{k} · D-030 ③) ──")
    if not has_recall:
        print("  ▲ 한쪽 런에 `recall_at` 이 없다 — Recall 도입 이전 런이다. **이 축은 못 잰다**")
    else:
        ra = sum(A[c]["recall_at"].get(k, 0.0) for c in common) / len(common)
        rb = sum(B[c]["recall_at"].get(k, 0.0) for c in common) / len(common)
        alla = sum(1 for c in common if A[c]["recall_at"].get(k, 0.0) >= 1.0)
        allb = sum(1 for c in common if B[c]["recall_at"].get(k, 0.0) >= 1.0)
        print(f"  Recall@{k} {ra:.4f} → {rb:.4f} ({rb - ra:+.4f})   "
              f"All@{k} {alla} → {allb} ({allb - alla:+d})")

        # 🔴 **회수에도 bootstrap 을 건다.** 이게 없던 동안 "Recall 이 일관되게 움직인다" 는
        # 관찰을 **판정으로 만들지 못했다** (`[실측 2026-09-16]` · D-055 ④ 에 `[별건]` 으로 남았던 것)
        rpairs = [(A[c]["recall_at"].get(k, 0.0), B[c]["recall_at"].get(k, 0.0)) for c in common]
        ro, rlo, rhi = bootstrap_mean(rpairs)
        rv = "**가른다**" if (rlo > 0 or rhi < 0) else "**못 가른다**"
        print(f"    Recall@{k} 평균 차이 {ro:+.4f} · 95% [{rlo:+.4f}, {rhi:+.4f}] → {rv}")

        # All@k 는 **이진값**이라 통과 수와 같은 함수를 쓴다 (gold 를 전부 회수했나)
        apairs = [(A[c]["recall_at"].get(k, 0.0) >= 1.0,
                   B[c]["recall_at"].get(k, 0.0) >= 1.0) for c in common]
        ao, alo, ahi = bootstrap(apairs)
        av = "**가른다**" if (alo > 0 or ahi < 0) else "**못 가른다**"
        print(f"    All@{k}    개수 차이 {ao:+d}건 · 95% [{alo:+d}, {ahi:+d}] → {av}")
        moved = [(c, B[c]["recall_at"].get(k, 0.0) - A[c]["recall_at"].get(k, 0.0)) for c in common]
        moved = [m for m in moved if abs(m[1]) > 1e-9]
        if not moved:
            print("  회수율이 바뀐 문항 없음")
        for cid, d in sorted(moved, key=lambda x: -abs(x[1]))[:10]:
            print(f"    {'✅' if d > 0 else '🔴'} {cid:6} {d:+.2f}  "
                  f"(gold {B[cid]['gold_count']}건)")

    print(f"\n  ▲ **채택 판정은 이 표가 아니라 case 단위 증거로 한다** (D-026).")
    print(f"     여기서 보는 것은 *무엇이 고쳐졌고 무엇이 깨졌나* 뿐이다.")


if __name__ == "__main__":
    main()
