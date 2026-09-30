#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/18_golden_split.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""03 골든셋 — **층화 분할과 동결.** 코퍼스 독립이다.

    python 18_golden_split.py --golden eval/golden/v3/queries.jsonl \
        --targets eval/golden/v3/targets.json --out-dir eval/golden/v3      # 계획만 본다
    python 18_golden_split.py ... --seal                                    # 실제로 가른다

**왜 처음부터 가르나** — v1 의 실패가 여기였다. 36문항 전부를 7시즌 보면서 실험을 돌린 뒤에
쪼갰고, 그건 이미 본 데이터다. 판정 8건이 그래서 막혔다. **나중에 쪼갠 것은 홀드아웃이 아니다.**

세 가지를 지킨다.

  1 **층화**       dev 와 test 의 분포가 같아야 dev 판정이 test 로 이전된다.
                  축은 `유형 × 출처`. **난이도는 안 쓴다** — 실측이 뒤집혀 있다(easy 22.5% < hard 36.0%)
  2 **결정론**     같은 입력에 같은 분할. seed 고정 · 후보를 여러 개 만들어 **균형이 가장 좋은 것**을 고른다
  3 **재분할 금지** 한 번 봉인하면 다시 못 가른다. 다시 뽑으면 test 를 본 셈이 된다

기본은 **계획만 보여준다**(dry-run). `--seal` 을 줘야 파일이 생긴다 —
봉인은 되돌릴 수 없으므로 손이 미끄러져 일어나면 안 된다.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, pathlib, random, sys


def load(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def profile(items: list[dict]) -> dict:
    """분포를 한 덩어리로 — dev 와 test 를 견주는 데 쓴다."""
    doc = collections.Counter(d for i in items for d in (i.get("gold_docs") or []))
    ev = collections.Counter()
    for i in items:
        for an in (i.get("gold_anchors") or []):
            ev[an.get("hit_type", "table")] += 1
        for loc in (i.get("span_loc") or []):
            parts = loc.split()
            ev[parts[2] if len(parts) > 2 else "?"] += 1
    return {"doc": doc, "ev": ev}


def imbalance(dev: list[dict], test: list[dict]) -> float:
    """두 쪽 분포가 얼마나 다른가 — 0 이 가장 좋다. 비율 차이의 절대합."""
    score = 0.0
    for key in ("doc", "ev"):
        a, b = profile(dev)[key], profile(test)[key]
        sa, sb = sum(a.values()) or 1, sum(b.values()) or 1
        for k in set(a) | set(b):
            score += abs(a.get(k, 0) / sa - b.get(k, 0) / sb)
    return score


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 층화 분할·동결")
    ap.add_argument("--golden", required=True, type=pathlib.Path)
    ap.add_argument("--targets", required=True, type=pathlib.Path)
    ap.add_argument("--out-dir", type=pathlib.Path, help="안 주면 --golden 옆")
    ap.add_argument("--dev-only", nargs="*", default=[],
                    help="추가로 dev 에 고정할 문항 id — 변별력 없는 문항(전원 성공·전원 실패)")
    ap.add_argument("--tries", type=int, default=400, help="후보 분할 수. 균형이 가장 좋은 것을 고른다")
    ap.add_argument("--seed", type=int, default=42, help="결정론 — 같은 입력에 같은 분할")
    ap.add_argument("--seal", action="store_true",
                    help="**실제로 가른다.** 안 주면 계획만 본다. 봉인은 되돌릴 수 없다")
    a = ap.parse_args()

    items = load(a.golden)
    T = json.loads(a.targets.read_text())
    S = T.get("split") or {}
    if not S:
        sys.exit("✗ targets.json 에 split 이 없다")
    out = a.out_dir or a.golden.parent
    seal_f = out / "SEALED.json"

    # ── 재분할 금지 ──────────────────────────────────────────────────────
    if seal_f.exists():
        old = json.loads(seal_f.read_text())
        print(f"✗ **이미 봉인됐다** ({old.get('sealed_at','?')})")
        print(f"  dev {old.get('n_dev')} / test {old.get('n_test')} · "
              f"golden sha {old.get('golden_sha','')[:12]}")
        print("  다시 가르면 test 를 본 셈이 된다 — 홀드아웃이 죽는다.")
        print("  정말 다시 만들려면 새 판본(v4)을 만든다. 이 파일을 지우지 않는다")
        return 2

    per = S.get("per_type") or {}
    dev_only_types = set(S.get("dev_only_types") or [])
    pinned = set(a.dev_only)

    by_type = collections.defaultdict(list)
    for it in items:
        by_type[it.get("type")].append(it)

    print(f"■ 층화 분할  {a.golden}  {len(items)}문항")
    print(f"  축 {S.get('stratify_by')} · dev {S.get('dev')} / test {S.get('test')}")
    if dev_only_types:
        print(f"  dev 전용 유형 {sorted(dev_only_types)} — {S.get('_dev_only_why','')[:60]}…")
    if pinned:
        print(f"  dev 고정 문항 {sorted(pinned)}")

    # ── 후보를 여러 개 만들어 균형이 가장 좋은 것을 고른다 ───────────────
    rng = random.Random(a.seed)
    best, best_score = None, None
    for _ in range(a.tries):
        dev, test = [], []
        for t, group in by_type.items():
            want_test = 0 if t in dev_only_types else (per.get(t, [len(group), 0])[1])
            pool = [g for g in group if g.get("id") not in pinned]
            fixed = [g for g in group if g.get("id") in pinned]
            rng.shuffle(pool)
            test += pool[:want_test]
            dev += pool[want_test:] + fixed
        sc = imbalance(dev, test)
        if best_score is None or sc < best_score:
            best, best_score = (dev, test), sc
    dev, test = best

    # ── 검증 ─────────────────────────────────────────────────────────────
    print(f"\n■ 분할 결과  dev {len(dev)} / test {len(test)}  · 균형점수 {best_score:.3f} (0 이 최선)")
    ok = True
    if len(dev) != S.get("dev") or len(test) != S.get("test"):
        print(f"  ▲ 선언({S.get('dev')}/{S.get('test')})과 다르다 — 문항 수가 목표에 못 미친 것이다")
        ok = False

    print(f"\n{'유형':16}{'dev':>5}{'test':>6}{'목표':>10}")
    print("-" * 40)
    for t in sorted(by_type):
        d = sum(1 for x in dev if x.get("type") == t)
        e = sum(1 for x in test if x.get("type") == t)
        want = per.get(t)
        mark = "" if not want else ("  ○" if [d, e] == want else f"  ▲ {want}")
        print(f"{t:16}{d:>5}{e:>6}{'/'.join(map(str,want)) if want else '—':>10}{mark}")
        if want and [d, e] != want:
            ok = False

    print(f"\n■ 분포 비교 — dev 와 test 가 닮아야 판정이 이전된다")
    for key, label in (("doc", "출처"), ("ev", "근거 구조")):
        pd_, pt = profile(dev)[key], profile(test)[key]
        sd, st = sum(pd_.values()) or 1, sum(pt.values()) or 1
        print(f"\n  [{label}]")
        for k in sorted(set(pd_) | set(pt)):
            a_, b_ = pd_.get(k, 0) / sd * 100, pt.get(k, 0) / st * 100
            flag = "  ▲" if abs(a_ - b_) > 15 else ""
            print(f"    {str(k):16} dev {a_:5.1f}%  test {b_:5.1f}%  ({b_-a_:+5.1f}p){flag}")

    if [x for x in test if x.get("type") in dev_only_types]:
        print("\n  ✗ dev 전용 유형이 test 에 들어갔다 — 코드 결함이다")
        ok = False

    # ── 봉인 ─────────────────────────────────────────────────────────────
    if not a.seal:
        print(f"\n○ **계획만 보였다.** 실제로 가르려면 `--seal` 을 준다")
        print(f"  {'판정 통과' if ok else '▲ 위 ▲ 표시를 먼저 본다'}")
        return 0 if ok else 1
    if not ok:
        print("\n✗ 검증에 걸린 게 있다. **고치기 전에 봉인하지 않는다**")
        return 2

    sha = hashlib.sha256(a.golden.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("dev", dev), ("test", test)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in sorted(part, key=lambda x: x.get("id",""))) + "\n")
    seal_f.write_text(json.dumps({
        "sealed_at": "생성 시각은 기록하지 않는다 — 재현성을 위해 입력 해시로 식별한다",
        "golden": str(a.golden), "golden_sha": sha,
        "n_dev": len(dev), "n_test": len(test),
        "seed": a.seed, "tries": a.tries, "imbalance": round(best_score, 4),
        "dev_only_types": sorted(dev_only_types), "pinned_dev": sorted(pinned),
        "test_ids": sorted(x.get("id") for x in test),
        "rule": "test 는 1회만 개봉한다. 최종 후보 2~3개 확정 시점에만. "
                "paired bootstrap · CI 가 0 을 포함하면 무승부다",
    }, ensure_ascii=False, indent=1))
    print(f"\n→ {out/'dev.jsonl'} ({len(dev)})")
    print(f"→ {out/'test.jsonl'} ({len(test)})  **봉인됨**")
    print(f"→ {seal_f}")
    print(f"\n  ⚠️ **test 는 지금부터 보지 않는다.** {S.get('test_seal',{}).get('when','최종 후보 확정 시점')}에 1회만 연다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
