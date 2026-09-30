"""골든 문항의 `split` 을 바꾼다 — **판을 올리면서** (P-070 · 2026-09-29).

    ./run.sh golden-mark <golden.jsonl> --split frozen_regression --note "…"   [--ids Q01,Q02]  [--go]

기본은 계획만 보인다. `--go` 를 줘야 쓴다. 쓰면 `<golden>.version` 에 한 줄을 덧붙여 판이 오른다 —
내용이 바뀌었으므로 옛 런과 직접 비교하지 않는다(RUNBOOK §6). `split` 만 바뀌고 문항 본문은 그대로다.

🔴 왜 이 도구가 있나 — 기존 12문항은 R4 튜닝·eval 에 반복 노출됐다. 그걸 `heldout` 으로 봉인하면
"held-out 에서 나왔다" 는 말이 거짓이 된다(`golden_split.py` 머리말: *나중에 쪼갠 것은 홀드아웃이 아니다*).
그래서 `frozen_regression` 으로 **이름을 바로 붙인다** — 회귀 기준으로는 계속 쓴다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.schema.case import CaseSplit                             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="골든 문항의 split 을 바꾼다(판을 올린다)")
    ap.add_argument("golden")
    ap.add_argument("--split", required=True, choices=[s.value for s in CaseSplit])
    ap.add_argument("--note", required=True, help="왜 바꾸나 — .version 에 그대로 남는다")
    ap.add_argument("--ids", default=None, help="쉼표로 이은 case_id. 없으면 전부")
    ap.add_argument("--go", action="store_true", help="실제로 쓴다. 없으면 계획만")
    a = ap.parse_args()

    p = Path(a.golden)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = set(a.ids.split(",")) if a.ids else None
    hit = [r for r in rows if ids is None or r.get("case_id") in ids]
    if ids is not None and len(hit) != len(ids):
        print(f"✗ 못 찾은 id: {sorted(ids - {r.get('case_id') for r in hit})}")
        return 1
    before = {}
    for r in hit:
        before[r.get("split")] = before.get(r.get("split"), 0) + 1
    print(f"■ {p.name} — {len(rows)}문항 중 {len(hit)}건: split {before} → {a.split}")
    if a.split == CaseSplit.HELDOUT.value and any(r.get("split") != "heldout" for r in hit):
        # 🔴 이미 노출된 문항을 heldout 이라 부르는 것은 이 도구가 막는다 — 새 문항은 작성 시점에 heldout 으로 만든다
        print("✗ 기존 문항을 heldout 으로 바꾸지 않는다 — 노출된 문항은 held-out 이 아니다. 새 문항을 heldout 으로 작성한다")
        return 2
    if not a.go:
        print("○ 계획만 보였다. 쓰려면 --go")
        return 0
    for r in hit:
        r["split"] = a.split
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    vfile = p.with_suffix(p.suffix + ".version")
    old = vfile.read_text(encoding="utf-8").strip() if vfile.is_file() else ""
    vfile.write_text(f"{old} · split={a.split}({len(hit)}) — {a.note}\n".lstrip(" ·"), encoding="utf-8")
    print(f"● 썼다 — {p} · 판: {vfile.read_text(encoding='utf-8').strip()[-120:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
