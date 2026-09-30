#!/usr/bin/env python3
r"""층 6 — **사람 검토 판정을 받아 골든셋을 `approved` 로 승격한다** (C-8 · C-11).

```
./run.sh golden-promote --golden corpus/golden/queries.jsonl \
    --verdicts corpus/golden/verdicts.json --out corpus/golden/approved.jsonl
```

🔴 **왜 필요한가** — 사슬의 한 칸이 비어 있었다.

| 단계 | 내는 것 | 어휘 |
|---|---|---|
| `golden-review`(HTML) | `{"B:<문항>"·"AN:<쪽>:<n>": {v: ok\|fix\|no}}` | 판정 |
| `golden-build` | `{문항: {status, why}}` | `draft`·`verified`·`revised` |
| `GoldenCase` 계약 | `status` + `VerificationRecord` | `draft`·`reviewed`·`approved` |

**판정 → 계약 사이에 변환기가 없었다.** 그래서 코퍼스마다 일회성 스크립트나 문자열 관례로
메워졌고(`golden_fixes.py` 는 앞 경제 코퍼스 id 가 박힌 채 남아 있다), 실제로 2026-09-21
승격은 **사람이 파일을 손으로 고쳐서** 했다.

🔴 **`source` 문자열을 파싱하지 않는다** — `golden_migrate.to_verification` 은
*"source 에 '대조' 가 있나"* 로 approved 를 정한다(legacy). 그 관례가 없는 코퍼스는
**전건이 `reviewed` 로 떨어져 기본 로더에서 평가 대상 0건**이 된다. 여기는
**판정 파일과 대조자를 받아 `VerificationRecord` 를 구조로 쓴다.**

▲ **legacy 를 지우지 않았다** — 앞 코퍼스가 그 경로로 만들어져 있다. 새 코퍼스가 이쪽을 쓴다.

## 승격 조건 — **전건 만족해야 파일을 쓴다**

하나라도 어긋나면 **아무것도 쓰지 않는다.** 일부만 승격하면 *"왜 이것만 approved 인가"* 가
기록 어디에도 안 남는다.

    ① 문항마다 `B:<case_id>` 판정이 있고, **마지막 라운드**가 `ok`
    ② 근거 판정(`A:`·`AN:`)이 전부 마지막 라운드 `ok`
    ③ 근거 판정 수가 골든셋의 근거 수와 같다 — **검토가 전부를 덮었다**
    ④ `after` 가 적힌 판정은 지금 값과 일치한다 (사람이 본 값 = 기록된 값)

## split (C-11)

🔴 **계약이 정본이다** — `GoldenCase.split`(`dev`·`heldout`)로 통일한다.
`golden-split` 이 내는 `SEALED.json{test_ids}` 는 **봉인 기록**으로 남기고
여기서 `split` 필드를 채우는 **입력**으로만 쓴다. `test` → `heldout` 대응은 여기 한 곳이다.
(계약 docstring: *"파일 두 개로만 가르면 경로를 바꿔 읽는 것으로 우회되고 그 우회가 기록에 안 남는다"*)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402
import identity                                                    # noqa: E402

from rag.schema.case import CaseSplit, CaseStatus, GoldenCase, VerificationRecord  # noqa: E402


def _to_evidence():
    """🔴 **지연 import 다** — `golden_migrate` 는 **모듈 최상위**에서
    `identity.verifier()` 를 부른다(`:55`). 위에서 import 하면 `--help` 조차
    `RAGKIT_VERIFIER` 없이는 선다. **import 가 곧 실행이다**(C1).
    ▲ 근본 해결은 `to_evidence` 를 `rag/` 로 올리는 것이고 그건 별건이다.
    """
    from golden_migrate import to_evidence
    return to_evidence

#: 판정 어휘. `golden-review` HTML 이 내는 값이다
OK, FIX, NO = "ok", "fix", "no"
#: 문항 판정 접두어 · 근거 판정 접두어
CASE_PREFIX = "B:"
EVIDENCE_PREFIXES = ("A:", "AN:")


def load_verdicts(p: Path) -> dict[str, list[dict]]:
    """판정을 `{타깃: [라운드 순 판정…]}` 으로 읽는다. **두 형식을 다 받는다.**

    ① `golden-review` export (dict) — `{"B:Q01": {"v": "ok", "m": "…"}}`. 라운드 없음 ⇒ 1
    ② JSONL — `{"target": "B:Q01", "verdict": "ok", "round": 2, "after": {…}}`

    🔴 **②를 만든 이유** — fix 를 지적하고 고친 뒤 다시 보는 것은 **범용 절차**지만,
    그걸 *파일 두 개*로 가르면 그 코퍼스의 절차가 형식에 박힌다. 라운드는 **데이터**다.
    """
    raw = p.read_text(encoding="utf-8").strip()
    out: dict[str, list[dict]] = defaultdict(list)

    # 🔴 **`startswith("{")` 로 가르지 않는다** — JSONL 의 **첫 줄도 `{`** 로 시작한다.
    # 실제로 그렇게 짰다가 테스트가 잡았다. **파싱해 보고 정한다** — 모양이 아니라 결과로 안다
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):                  # ① review export
        for target, v in parsed.items():
            if not isinstance(v, dict):
                raise SystemExit(f"🔴 판정 형식이 아니다: {target} → {v!r}")
            out[target].append({"verdict": v.get("v"), "round": int(v.get("round", 1)),
                                "memo": v.get("m"), "after": v.get("after")})
    else:                                         # ② JSONL
        for line in raw.splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if "target" not in d or "verdict" not in d:
                raise SystemExit(f"🔴 `target`·`verdict` 가 필요하다: {line[:80]}")
            out[d["target"]].append({"verdict": d["verdict"], "round": int(d.get("round", 1)),
                                     "memo": d.get("memo"), "after": d.get("after")})

    for t in out:                                 # 라운드 순으로 — 마지막이 최종 판정이다
        out[t].sort(key=lambda r: r["round"])
    return dict(out)


def final(rounds: list[dict]) -> dict:
    """**마지막 라운드가 최종이다.** fix 를 고친 뒤 ok 로 닫는 것이 정상 경로다."""
    return rounds[-1]


def check(rows: list[dict], verdicts: dict[str, list[dict]]) -> list[str]:
    """승격 조건을 전부 본다. **문제를 모아서 돌려준다** — 처음 하나에서 멈추지 않는다.

    한 건만 알려주면 고치고 다시 돌리기를 반복하게 된다. 사람 검토는 그 왕복이 비싸다.
    """
    problems: list[str] = []
    case_ids = [r["id"] for r in rows]

    # ① 문항 판정
    for cid in case_ids:
        key = f"{CASE_PREFIX}{cid}"
        if key not in verdicts:
            problems.append(f"{cid}: 문항 판정(`{key}`)이 없다")
            continue
        f = final(verdicts[key])
        if f["verdict"] != OK:
            problems.append(f"{cid}: 문항 판정이 `{f['verdict']}`(라운드 {f['round']}) — "
                            f"고친 뒤 ok 로 닫아야 한다{' · ' + f['memo'] if f.get('memo') else ''}")

    # ② 근거 판정
    ev_targets = [t for t in verdicts if t.startswith(EVIDENCE_PREFIXES)]
    for t in ev_targets:
        f = final(verdicts[t])
        if f["verdict"] != OK:
            problems.append(f"{t}: 근거 판정이 `{f['verdict']}`(라운드 {f['round']})")

    # ③ 검토가 전부를 덮었나 — **분모를 세지 않으면 "재서 0건" 과 "안 쟀다" 가 같아진다**
    to_evidence = _to_evidence()
    n_ev = sum(len(to_evidence(r)[0]) for r in rows)
    if len(ev_targets) != n_ev:
        problems.append(f"근거 판정 {len(ev_targets)}건인데 골든셋 근거는 {n_ev}건 — "
                        f"검토가 전부를 덮지 않았다")

    # ④ after 대조 — 적혀 있을 때만 본다
    by_id = {r["id"]: r for r in rows}
    for t, rounds in verdicts.items():
        f = final(rounds)
        if not f.get("after") or not t.startswith(CASE_PREFIX):
            continue
        cid = t[len(CASE_PREFIX):]
        row = by_id.get(cid)
        if row is None:
            continue
        for k, want in f["after"].items():
            got = row.get(k)
            if got != want:
                problems.append(f"{cid}: 2차에서 본 `{k}`={want!r} 인데 지금 값은 {got!r} — "
                                f"사람이 본 값과 기록이 다르다")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True, type=Path, help="build 형식 JSONL (문항 정본)")
    ap.add_argument("--verdicts", required=True, type=Path,
                    help="사람 판정 — review export(JSON) 또는 JSONL(round 포함)")
    # 🔴 **대조자는 identity 축이다** (P-045) — 미지정이면 선다. 인자는 override 다
    ap.add_argument("--verified-by", default=None,
                    help="대조자 id. 기본은 RAGKIT_VERIFIER. **실명을 쓰지 않는다** — 산출물로 나간다")
    ap.add_argument("--verified-at", default=None, help="ISO 날짜. 기본은 오늘")
    ap.add_argument("--sealed", type=Path, default=None,
                    help="golden-split 의 SEALED.json — `test_ids` 를 heldout 으로 옮긴다 (C-11)")
    ap.add_argument("--out", type=Path, default=None, help="GoldenCase JSONL 출력")
    ap.add_argument("--dry-run", action="store_true", help="조건만 대조하고 **아무것도 쓰지 않는다**")
    a = ap.parse_args()

    rows = [json.loads(l) for l in a.golden.read_text(encoding="utf-8").splitlines() if l.strip()]
    verdicts = load_verdicts(a.verdicts)
    verified_by = a.verified_by or identity.verifier()

    print(f"■ 골든셋 {len(rows)}건 · 판정 타깃 {len(verdicts)}개 · 대조자 {verified_by}")

    problems = check(rows, verdicts)
    if problems:
        print(f"\n🔴 승격하지 않는다 — 어긋난 것 {len(problems)}건")
        for p in problems:
            print(f"    · {p}")
        print("\n  ▲ **전건 만족해야 쓴다.** 일부만 승격하면 왜 이것만 approved 인지가 기록에 안 남는다")
        raise SystemExit(2)
    print("  ✅ 승격 조건 전건 만족")

    # ── split (C-11) — 계약 필드로 통일한다 ────────────────────────────
    heldout: set[str] = set()
    if a.sealed:
        heldout = set(json.loads(a.sealed.read_text(encoding="utf-8")).get("test_ids") or [])
        print(f"  봉인 기록에서 heldout {len(heldout)}건 — 나머지는 dev")
    else:
        print("  ▲ `--sealed` 가 없다 — **전건 dev** 다. 아직 안 가른 상태로 본다")

    ver = VerificationRecord(
        against_original=True, verified_by=verified_by,
        verified_at=datetime.fromisoformat(a.verified_at) if a.verified_at else datetime.now(),
        note=f"사람 검토 판정 {len(verdicts)}건 전건 ok — `{a.verdicts.name}` 기준 승격")

    to_evidence = _to_evidence()
    cases, errors = [], []
    for r in rows:
        try:
            ev, _ = to_evidence(r)
            cases.append(GoldenCase(
                case_id=r["id"], query=r["q"], type=r.get("type", ""),
                answerable=bool(r.get("answerable", True)),
                split=CaseSplit.HELDOUT if r["id"] in heldout else CaseSplit.DEV,
                status=CaseStatus.APPROVED, verification=ver,
                expected_answer=r.get("answer"), intent=r.get("targets"),
                gold_evidence=ev, judge_criteria=r.get("judge_criteria"),
                diagnostic_tags=[f"difficulty:{r['difficulty']}"] if r.get("difficulty") else []))
        except Exception as e:                    # 계약 위반은 여기서 드러난다
            errors.append(f"{r.get('id')}: {e}")
    if errors:
        print(f"\n🔴 계약 위반 {len(errors)}건 — 쓰지 않는다")
        for e in errors:
            print(f"    · {e}")
        raise SystemExit(2)

    n_held = sum(1 for c in cases if c.split is CaseSplit.HELDOUT)
    print(f"  approved {len(cases)}건 (dev {len(cases)-n_held} · heldout {n_held})")

    if a.dry_run or not a.out:
        print("\n▲ 쓰지 않았다 — `--out` 을 주고 `--dry-run` 을 빼면 쓴다")
        return
    a.out.write_text("\n".join(c.model_dump_json(exclude_none=False) for c in cases) + "\n",
                     encoding="utf-8")
    print(f"\n→ {a.out} · {len(cases)}건")


if __name__ == "__main__":
    main()
