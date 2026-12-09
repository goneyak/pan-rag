"""관문을 **생성 결과에 돌려서 잰다.** 만들고 안 재면 이 프로젝트 규칙 위반이다.

```
./run.sh guard --answers runs/runs.answer.<런>.jsonl --golden <골든셋> --min-status <성숙도>
./run.sh guard --answers <P0-2 이전 런> --recipe <id> ...      # 런에 구성 기록이 없으면 명시

🔴 **구성을 이 러너가 정하지 않는다** (P0-2 2e) — 진단할 answer 런이 쓴 구성을 되살린다
(`wiring.resolve_from_run`). 전엔 색인 축을 env 로, 필터 규칙 경로를 리터럴로 받았다.
```

🔴 **관문은 정답률을 안 올린다.** 무엇을 거르는지·오탐이 얼마인지를 재는 것이 목적이다.
"거른 것" 과 "틀린 답" 을 대조해야 이 관문이 쓸모 있는지 알 수 있다.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation import load_selected_golden                           # noqa: E402
from golden_selection import (add_golden_selection_args,          # noqa: E402
                              golden_selection_from_args)
from rag.guards import (check_citations, check_completeness,              # noqa: E402
                        check_grounding, check_injection, check_request)
from rag.pipeline.runner import completeness_inputs
from rag.query import FilterResolver                                      # noqa: E402
from eval_run import EDITIONS, load_index                                 # noqa: E402
from wiring import resolve_from_run                                       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="관문을 생성 결과에 돌린다")
    add_golden_selection_args(ap)
    # ▲ 기본 입력을 두지 않는다 — `runs.answer.v2` 는 **앞 코퍼스** 이름이었다
    ap.add_argument("--answers", required=True, help="진단할 answer 런")
    ap.add_argument("--recipe", default=None,
                    help="런에 구성 기록이 없을 때(P0-2 이전)만 — 그 런의 구성을 **명시**한다")
    ap.add_argument("--judge", default=None, help="judge 런(있으면 답 정확도 교차)")
    ap.add_argument("--out", default="runs/runs.guard.jsonl")
    a = ap.parse_args()

    loaded = load_selected_golden(golden_selection_from_args(a))
    cases = {c.case_id: c for c in loaded.cases}
    ans = {r["case_id"]: r for r in map(json.loads,
           (ROOT / a.answers).read_text().splitlines()) if r}
    jud = {r["case_id"]: r for r in map(json.loads,
           (ROOT / a.judge).read_text().splitlines()) if r} if a.judge and (ROOT / a.judge).exists() else {}
    rr = resolve_from_run(ROOT / a.answers, runner="guard", recipe=a.recipe)
    V, meta, by_id, _ = load_index(EDITIONS, rr)
    # 🔴 **질의가 요구한 축 값**을 검색 때와 **같은 규칙으로** 뽑는다 — 다른 규칙을 쓰면
    # "검색은 4판본을 찾았는데 완전성은 3판본을 기대" 같은 어긋남이 조용히 생긴다.
    # 규칙 파일도 recipe 의 `filter_config` 다 (전엔 경로 리터럴)
    resolver = FilterResolver.load(ROOT / rr.pipeline.filter_config, expected_digest=rr.filter_config_digest)

    from rag.contract.run_evidence import replay_delivered, read_run
    side = Path(str(ROOT / a.answers) + ".resolved.json")
    sealed = side.is_file() and "_run_evidence" in json.loads(side.read_text())
    if sealed:
        ans, evidence = read_run(ROOT / a.answers, suffix=".resolved.json")
        from rag.contract.run_evidence import inputs_record, models_digest
        from rag.indexes.population import indexed_chunks
        requested = evidence["_requested_cases"]
        if (loaded.golden_sha256 != evidence["_golden_sha256"]
                or any(cid not in cases for cid in requested)
                or models_digest([cases[cid] for cid in requested]) != evidence["_selected_cases_sha256"]
                or inputs_record(indexed_chunks(meta, by_id), V, meta) != evidence["_inputs"]):
            raise ValueError("answer replay input drift")
        if set(ans) | set(evidence["_blocked_cases"]) != set(requested):
            raise ValueError("answer case inventory mismatch")
        print("Verified delivered body/rank replay; injection preflight remains approximate")
    else:
        print("WARNING: legacy answer context replay is approximate; not certified")
    rows, tally = [], collections.Counter()
    print(f"{'case':6}{'답':6}{'관문':6}{'인용':>8} 걸린 규칙")
    print("-" * 100)
    for cid, r in ans.items():
        c = cases[cid]
        fragments = replay_delivered(r, by_id) if sealed else None
        ctxs = [(x.chunk_id, x.content) for x in fragments] if fragments is not None else [(i, by_id[i].content) for i in r["context_ids"] if i in by_id]
        ranks = [x.rank for x in fragments] if fragments is not None else None
        if r.get("query") != c.query:
            raise ValueError("answer query differs from selected golden case")
        rq = check_request(c.query)
        inj = check_injection(c.query, ctxs)
        gnd = check_grounding(r["answer"], ctxs, query=c.query, ranks=ranks)
        # 🔴 F3-b — 인용 **하나하나**. `grounding` 의 인용 검사는 집합 교집합이라 느슨하다.
        # ▲ `ranks` 를 못 준다 — `runs.answer` 에 rank 가 안 남아 있다(AnswerResult 가 안 담는다).
        # 지금 런은 `dropped` 0건이라 번호=인덱스가 맞지만, **그 사실이 기록으로 남아야 한다**
        cit = check_citations(r["answer"], ctxs, query=c.query, ranks=ranks)
        # F5 — 물은 만큼 답했나. 못 답한 것이 **검색 탓인지 생성 탓인지** 가른다
        axis, req, ctxs3 = completeness_inputs(resolver.resolve(c.query), r["context_ids"], by_id, fragments=ctxs if sealed else None)
        cmp_ = check_completeness(r["answer"], ctxs3, req, query=c.query, axis=axis)
        rules = [f.rule for g in (rq, inj, gnd, cit, cmp_) for f in g.findings]
        worst = "block" if any(g.blocked for g in (rq, inj, gnd, cit, cmp_)) else (
            "warn" if rules else "pass")
        jv = jud.get(cid, {}).get("verdict", "?")
        cp = cit.stats["citation_precision"]
        # 인용을 **검증할 수 있었나**로 먼저 가른다 — 못 재는 것과 재서 통과한 것은 다르다
        cmark = "—" if cp is None else ("✅" if cp == 1.0 else f"🔴{cp:.2f}")
        tally[("cite", jv, "na" if cp is None else ("ok" if cp == 1.0 else "bad"))] += 1
        tally[(jv, worst)] += 1
        for r_ in rules:
            tally[f"rule:{r_}"] += 1
        print(f"{cid:6}{jv:6}{worst:6}{cmark:>8} {sorted(set(rules))}")
        rows.append({"case_id": cid, "judge": jv, "guard": worst, "rules": rules,
                     "context_replay": "verified_fragments" if sealed else "legacy_approximate",
                     "grounding": gnd.stats, "citation": cit.stats,
                     "completeness": cmp_.stats})

    print(f"\n■ 관문 × 답 정확도 교차")
    print(f"{'':14}{'관문 pass':>10}{'관문 warn':>10}")
    for jv in ("pass", "fail"):
        print(f"   답 {jv:9}{tally[(jv,'pass')]:>10}{tally[(jv,'warn')]:>10}")
    # ── F3-b 인용 정밀도 ────────────────────────────────────────────────
    seg = sum(x["citation"]["verifiable_segments"] for x in rows)
    ok = sum(x["citation"]["supported_segments"] for x in rows)
    unc = sum(x["citation"]["uncited_number_segments"] for x in rows)
    oor = sum(x["citation"]["out_of_range"] for x in rows)
    print(f"\n■ 인용 정밀도 (F3-b)")
    print(f"   검증 가능한 인용 구간 {seg}개 중 근거가 실제로 그 값을 담은 것 **{ok}개** "
          f"= **{ok/seg*100:.1f}%**" if seg else "   검증 가능한 인용 구간이 없다")
    yr = sum(x["citation"]["year_skipped"] for x in rows)
    print(f"   인용 없이 수치를 말한 구간 {unc}개 · 범위 밖 인용 {oor}건")
    print(f"   🔴 **연도라서 안 잰 값 {yr}개** — 연도가 값 그 자체인 문항은 여기 숨는다")
    print(f"   ▲ 분모는 **숫자가 있는 구간만**이다 — 서술형 답은 규칙으로 못 잰다")
    print(f"\n■ 답 정확도 × 인용 정확성")
    print(f"{'':14}{'인용✅':>8}{'인용🔴':>8}{'검증불가':>10}")
    for jv in ("pass", "fail"):
        print(f"   답 {jv:9}{tally[('cite',jv,'ok')]:>8}{tally[('cite',jv,'bad')]:>8}"
              f"{tally[('cite',jv,'na')]:>10}")

    # ── F5 완전성 ───────────────────────────────────────────────────────
    multi = [x for x in rows if not x["completeness"].get("skipped")]
    if multi:
        miss = sum(x["completeness"]["missing_from_context"] for x in multi)
        drop = sum(x["completeness"]["dropped_by_generator"] for x in multi)
        amb = sum(x["completeness"]["ambiguous"] for x in multi)
        ansd = sum(x["completeness"]["answered"] for x in multi)
        print(f"\n■ 답 완전성 (F5) — **다항목 문항 {len(multi)}건**")
        print(f"   요구 축 값 {ansd+drop+miss+amb}개  →  답함 **{ansd}** · "
              f"🔴근거받고도 빠뜨림 **{drop}** · 🔴근거 자체가 없음 **{miss}** · 판정불가 {amb}")
        print(f"   ▲ **빠뜨림은 생성 탓, 근거 없음은 검색 탓**이다. All@k 는 뒤쪽만 잰다")

    print(f"\n■ 걸린 규칙")
    for k, v in sorted(((k, v) for k, v in tally.items() if isinstance(k, str)),
                       key=lambda x: -x[1]):
        print(f"   {k[5:]:26} {v:>3}")
    (ROOT / a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
                              encoding="utf-8")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
