"""§2 **Parsing QA 게이트** — `parser status = ok` 와 `parsing QA = pass` 를 가른다.

```
./run.sh parsing-qa --parsed corpus/elements/m2026-07.jsonl \
    --fidelity-items corpus/golden/items.parser.jsonl \
    --fidelity-status corpus/golden/queries.parser.jsonl \
    --policy corpus/parsing-qa.json
```

**판정 로직이 여기 없다.** 계측은 `rag/evaluation/parser_fidelity.py`, 판정은
`rag/evaluation/parsing_qa.py`, 합격선은 `--policy` 가 가리키는 **코퍼스 선언**이다.
이 파일은 **읽어서 부르고 그려주는 것**뿐이다 — audit C1(스크립트가 라이브러리 자리에
있다)을 Parsing QA 에서 다시 만들지 않기 위해서다.

🔴 **exit code 가 계약이다.** CI 에 한 줄로 들어가야 한다.
    0  PASS
    2  FAIL
    3  NOT_MEASURED — **통과가 아니다.** 잴 수 없었다는 사실을 0 으로 내보내지 않는다
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation.parser_fidelity import (evaluate_parser_fidelity,   # noqa: E402
                                            load_units)
from rag.evaluation.parsing_qa import (QAVerdict, check_parsing_qa,     # noqa: E402
                                       load_qa_policy)
from rag.schema.case import CaseStatus                            # noqa: E402

EXIT = {QAVerdict.PASS: 0, QAVerdict.FAIL: 2, QAVerdict.NOT_MEASURED: 3}
MARK = {QAVerdict.PASS: "PASS", QAVerdict.FAIL: "FAIL", QAVerdict.NOT_MEASURED: "NOT_MEASURED"}
#: 성숙도 순서. `load_golden` 과 같은 어휘를 쓴다 — 두 벌이 되면 갈라진다
ORDER = [s.value for s in CaseStatus]


def _cases_meet_status(status_file: Path | None, required: str) -> tuple[bool, str]:
    """🔴 **정책은 요구를 말하고 데이터는 실제를 말한다.** 여기가 그 대조다.

    파일을 안 주면 *"검증됐다"* 로 넘기지 않는다 — **모르면 차단**이다.
    """
    if status_file is None:
        return False, "충실도셋 성숙도를 확인할 파일이 없다 (--fidelity-status)"
    rows = [json.loads(l) for l in status_file.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if not rows:
        return False, f"{status_file} 가 비었다"
    need = ORDER.index(required)
    low = [r.get("id") or r.get("case_id") for r in rows
           if ORDER.index(r.get("status", "draft")) < need]
    if low:
        return False, f"성숙도가 {required} 미만인 문항 {len(low)}건 — {', '.join(map(str, low[:6]))}"
    return True, f"{len(rows)}건 모두 {required} 이상"


def main() -> int:
    ap = argparse.ArgumentParser(description="Parsing QA — 구조 + 충실도 2층 게이트")
    ap.add_argument("--parsed", required=True, type=Path,
                    help="판정할 파싱본(element JSONL 또는 그 디렉터리)")
    ap.add_argument("--fidelity-items", required=True, type=Path,
                    help="충실도 문항 명세. **근거가 원본 이미지에만 있는 것**")
    ap.add_argument("--fidelity-status", type=Path,
                    help="문항 성숙도를 읽을 골든셋(조립본). 🔴 **안 주면 NOT_MEASURED 다**")
    ap.add_argument("--policy", required=True, type=Path,
                    help="이 코퍼스의 acceptance policy. **기본값 없다** — 합격선은 코퍼스가 선언한다")
    ap.add_argument("--max-ambiguity", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="기계가 읽는 형태로 낸다")
    a = ap.parse_args()

    structural, fidelity, min_case_status = load_qa_policy(a.policy)
    verified, why_status = _cases_meet_status(a.fidelity_status, min_case_status)
    fidelity = type(fidelity)(min_resolved=fidelity.min_resolved,
                              total_expected=fidelity.total_expected,
                              cases_verified=verified)

    items = [json.loads(l) for l in
             a.fidelity_items.read_text(encoding="utf-8").splitlines() if l.strip()]
    units = load_units(a.parsed)
    report = evaluate_parser_fidelity(items, units, max_ambiguity=a.max_ambiguity)
    verdict, gates = check_parsing_qa(units, report, structural=structural,
                                      fidelity=fidelity)

    by = {g.gate: g for g in gates}
    if a.json:
        print(json.dumps({
            "verdict": MARK[verdict],
            "parsed": str(a.parsed),
            "policy": str(a.policy),
            "cases_meet_status": {"required": min_case_status, "ok": verified,
                                  "why": why_status},
            "structural": {"verdict": MARK[by["structural"].verdict],
                           **by["structural"].stats,
                           "findings": list(by["structural"].findings)},
            "fidelity": {"verdict": MARK[by["fidelity"].verdict],
                         **by["fidelity"].stats,
                         "findings": list(by["fidelity"].findings)},
        }, ensure_ascii=False, indent=1))
        return EXIT[verdict]

    print(f"\n■ Parsing QA  ({a.parsed})\n")
    st = by["structural"]
    print(f"  Structural   {MARK[st.verdict]:13}"
          f"소스 단위 {st.stats['pages']} · element {st.stats['elements']}"
          f" · 빈칸 {st.stats['empty_ratio']:.0%} · 중복 {st.stats['duplicate_ratio']:.0%}")
    fg = by["fidelity"]
    print(f"  Fidelity     {MARK[fg.verdict]:13}"
          f"{fg.stats['resolved']}/{fg.stats['total']}"
          f"  (기준 {fg.stats['min_resolved']} · 성숙도 {min_case_status})")
    for g in gates:
        for f in g.findings:
            print(f"     🔴 {f}")
    if not verified:
        print(f"     ○ {why_status}")

    print(f"\n  Overall      **{MARK[verdict]}**")
    if verdict is QAVerdict.NOT_MEASURED:
        print("     🔴 **통과가 아니다.** 잴 수 없었다는 사실을 통과로 읽지 않는다")

    print("\n  ▲ 이 게이트가 **안 보는 것**")
    for g in gates:
        for n in g.not_checked:
            print(f"     · {n}")
    return EXIT[verdict]


if __name__ == "__main__":
    sys.exit(main())
