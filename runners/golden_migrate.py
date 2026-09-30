"""v3 JSONL(코퍼스 관례) → `GoldenCase`(계약) 마이그레이션 + 압박 리포트.

```
./run.sh golden-migrate --dev corpus/golden/dev.jsonl --test corpus/golden/test.jsonl \
    --out corpus/golden/cases.migrated.jsonl
./run.sh golden-migrate --dev corpus/golden/queries.jsonl      # 아직 안 가른 상태
```

🔴 **파일 이름을 박지 않는다** `[2026-09-21 실측]`. 앞 판은 `corpus/dev-v3.jsonl` ·
`corpus/test-v3.jsonl` 을 **하드코딩**했는데, 바로 앞 단계인 `golden_split` 은
`dev.jsonl`·`test.jsonl` 을 낸다. **이름도 경로도 안 맞아 사슬이 끊겨 있었다** —
`build → split → migrate → eval` 을 끝까지 돌려본 사람이 없었다는 뜻이다.
`--dev` 만 주면 **아직 안 가른 골든셋**도 그대로 받는다(전부 dev 로 본다).

**목적은 "전부 통과시키기" 가 아니다.** 스키마가 현실 데이터를 실제로 압박하는지를
보는 것이고, FAIL 은 스키마가 일하고 있다는 증거다.

쪼개는 규칙 — `[실측]` 근거는 v5 로그.
    gold_spans[i] + span_loc[i]   → GoldEvidence 1개 (match_policy=span)
    gold_anchors[j]               → GoldEvidence 1개 (match_policy=anchor)
같은 문항 안에 둘 다 있어도 **locator/modality 가 다르면 별개 근거**다.
span_loc 은 35건 전부 `판본 p.N kind` 포맷이고 gold_spans 와 1:1 이라 자동으로 갈린다.
"""
from __future__ import annotations

import os

import json
import re
import sys
import collections
from datetime import datetime
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402
import identity                                                    # noqa: E402

from pydantic import ValidationError

from rag.schema.case import (CaseSplit, CaseStatus, GoldAnchor, GoldEvidence,
                             GoldenCase, MatchMode, SourceLocator, VerificationRecord)
from rag.evaluation import CorpusCatalog, EvidencePolicy, Severity, validate_cases

GOLDEN = ROOT / "corpus"
# 🔴 **문서 id 형식을 박지 않는다** `[2026-09-21 실측]` — 앞 판은 `^(\d{4}-\d{2})` 라
# **판본 이름이 `YYYY-MM` 일 것**을 가정했다. 이 코퍼스의 문서 id 는 `m2026-07` 이라
# 전부 안 걸렸고, **인용 근거 4건이 조용히 사라졌다**(아래 참조). P-023 이 경계한 그것이다.
SPAN_LOC = re.compile(r"^(\S+)\s+p\.(\d+)\s+(\S+)$")      # "<문서> p.11 text"
VERIFIED_AT = re.compile(r"(\d{4}-\d{2}-\d{2})")

# corpus policy 자리 — 아직 파일로 분리하지 않았다. 여기서는 **경고만** 낸다.
# 판정에 쓰지 않는다: 길이 기준은 문서 특성이 정하는 것이라 계약이 알면 안 된다
MIN_SPAN_CHARS = 12
# 🔴 실명을 코드에 박지 않는다 (산출물 반출). 기존 기록과 맞추려면 env 로 준다
# 🔴 **최상위에서 부르지 않는다** `[09-27]` — 전엔 `identity.verifier()` 를 여기서 불러
# 이 모듈을 **import 만 해도** `RAGKIT_VERIFIER` 없이는 섰다. `to_evidence` 를 빌려 쓰는
# `golden_promote` 가 `--help` 조차 못 냈다. **import 가 곧 실행이다**(C1).
# 기본값을 만들지 않는 규율은 그대로다 — **쓰는 자리에서** 부른다
BACKFILL_REASON = "원 관례 문자열에 대조자 미기재 · 2026-09-14 마이그레이션 시 추정 기입"


def to_verification(source: str) -> VerificationRecord | None:
    """`source` 문자열에서 원본 대조 기록을 뽑는다.

    지금 관례는 `"... | 원본 대조 완료 2026-09-08"` 이다. **`verified_by` 가 없다** —
    관례 문자열이 사람을 안 적었기 때문이고, 이건 스키마가 잡아낸 구멍이다.

    `[결정]` 소급 기입한다. 이 코퍼스의 대조는 단독 작업이었으므로 대조자는 특정되지만,
    **기록이 아니라 추정으로 채운 값**이라 `note` 에 그 사실을 남긴다. 남기지 않으면
    다음 사람이 이것을 당시 기록으로 읽는다.
    """
    if "대조" not in (source or ""):
        return None
    m = VERIFIED_AT.search(source)
    return VerificationRecord(
        against_original=True,
        verified_by=identity.verifier(),        # ← 관례에 없어 소급 기입. note 가 그 사실을 갖는다
        verified_at=datetime.fromisoformat(m.group(1)) if m else None,
        note=f"{source} | verified_by 소급 기입({BACKFILL_REASON})",
    )


def to_status(row: dict, ver: VerificationRecord | None) -> CaseStatus:
    """`verified` 를 기계적으로 `approved` 로 올리지 않는다 — 대조 기록이 있어야 한다."""
    raw = row.get("status")
    if raw == "draft":
        return CaseStatus.DRAFT
    if ver is not None and ver.against_original:
        return CaseStatus.APPROVED
    return CaseStatus.REVIEWED                  # verified(무기록) · revised 는 전부 여기로 내려간다


def to_evidence(row: dict) -> tuple[list[GoldEvidence], list[str]]:
    """span 과 anchor 를 각각 독립 evidence 로 만든다. 두 번째 값은 corpus policy 경고."""
    out: list[GoldEvidence] = []
    warn: list[str] = []
    n = 0

    spans = row.get("gold_spans") or []
    locs = row.get("span_loc") or []
    for i, span in enumerate(spans):
        loc_raw = locs[i] if i < len(locs) else ""
        m = SPAN_LOC.match(str(loc_raw))
        if not m:
            # 🔴 **경고로 넘기지 않는다.** 앞 판은 `warn` 만 남기고 `continue` 했는데,
            # 그러면 근거를 잃은 채 *"계약 통과"* 로 찍힌다 — 조용한 무효다.
            # 근거가 사라지는 것은 문항이 죽는 것이라 **실패로 올린다**
            raise ValueError(
                f"span_loc 을 못 읽었다: {loc_raw!r} — 기대 형식 `<문서> p.<쪽> <유형>`. "
                f"근거를 잃은 채로 통과시키지 않는다")
        edition, page, kind = m.group(1), int(m.group(2)), m.group(3)
        n += 1
        if len(re.sub(r"\s+", "", span)) < MIN_SPAN_CHARS:
            # 짧은 span 은 우연 일치로 PASS 가 난다. 계약 위반은 아니고 **policy 경고**다
            warn.append(f"span 짧음({len(re.sub(r'\\s+', '', span))}자): {span[:24]!r}")
        out.append(GoldEvidence(
            evidence_id=f"EV-{n:02d}",
            source_document_id=edition,          # 이 코퍼스는 판본이 곧 문서다
            edition=edition,
            locator=SourceLocator(unit="page", page_start=page, page_end=page),
            modality=kind,                       # text · footnote · figure · table
            evidence_text=span,
            match_policy=MatchMode.SPAN,
        ))

    for anc in (row.get("gold_anchors") or []):
        n += 1
        page = anc.get("page")
        out.append(GoldEvidence(
            evidence_id=f"EV-{n:02d}",
            source_document_id=str(anc.get("doc") or ""),
            edition=anc.get("doc"),
            locator=SourceLocator(unit="page", page_start=page, page_end=page),
            modality=str(anc.get("hit_type") or ""),
            anchors=[GoldAnchor(label=str(anc.get("label") or ""),
                                values=[str(v) for v in (anc.get("values") or [])],
                                row_unique=anc.get("row_unique"),
                                n_units=anc.get("n_units"))],
            match_policy=MatchMode.ANCHOR,
        ))
    return out, warn


def convert(row: dict, split: CaseSplit) -> tuple[GoldenCase | None, str | None, list[str]]:
    ver = to_verification(str(row.get("source", "")))
    try:
        ev, warn = to_evidence(row)
    except ValueError as e:
        return None, str(e), []
    try:
        case = GoldenCase(
            case_id=row["id"],
            query=row["q"],
            type=row.get("type", ""),
            answerable=bool(row.get("answerable", True)),
            split=split,
            status=to_status(row, ver),
            verification=ver,
            expected_answer=row.get("answer"),
            intent=row.get("targets"),
            gold_evidence=ev,
            judge_criteria=row.get("judge_criteria"),
            diagnostic_tags=[f"difficulty:{row['difficulty']}"] if row.get("difficulty") else [],
        )
        return case, None, warn
    except (ValidationError, ValueError) as e:
        msg = ("; ".join(str(err.get("ctx", {}).get("error") or err["msg"]) for err in e.errors())
               if isinstance(e, ValidationError) else str(e))
        return None, msg, warn


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="v3 골든셋 → GoldenCase 계약")
    # 🔴 CLI 계약 (2026-09-29 · P-070 후속) — heldout 을 **frozen 12 와 섞거나 덮어쓰지 않고** 만들 수 있어야 한다.
    #   `--dev`·`--test` 는 각각 선택이고 **하나 이상** 필수 · `--out` 은 **필수, 기본값 없음**(전엔 기본이
    #   `cases.migrated.jsonl` 이라 실행 한 번에 frozen 파일이 덮였다) · 있는 out 은 `--overwrite` 없이는 fail
    ap.add_argument("--dev", type=Path, nargs="*", default=[],
                    help="dev 분할 v3 jsonl. 아직 안 갈랐으면 전체 파일을 준다")
    ap.add_argument("--test", type=Path, nargs="*", default=[],
                    help="heldout 분할 v3 jsonl. **작성 시점부터 heldout** 인 새 문항만 (P-070)")
    ap.add_argument("--out", type=Path, required=True,
                    help="출력 GoldenCase jsonl. 기본값 없음 — frozen 파일을 실수로 덮지 않기 위해서다")
    ap.add_argument("--overwrite", action="store_true", help="있는 --out 을 덮어쓴다. 없으면 선다")
    ap.add_argument("--catalog", type=Path, default=GOLDEN / "type_catalog.yaml")
    ap.add_argument("--policy", type=Path, default=GOLDEN / "evidence_policy.yaml")
    a = ap.parse_args()
    if not a.dev and not a.test:
        sys.exit("✗ --dev 또는 --test 중 하나는 있어야 한다")
    if a.out.exists() and not a.overwrite:
        sys.exit(f"✗ 출력이 이미 있다: {a.out} — 덮어쓰지 않는다. 확인 뒤 --overwrite")

    rows: list[tuple[dict, CaseSplit]] = []
    for paths, split in ((a.dev, CaseSplit.DEV), (a.test, CaseSplit.HELDOUT)):
        for f in paths:
            if not f.is_file():
                sys.exit(f"✗ 없는 파일: {f}")
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append((json.loads(line), split))
    if not rows:
        # 🔴 빈 입력을 조용히 통과시키지 않는다 — "0건 마이그레이션 성공" 이 가장 나쁘다
        sys.exit("✗ 문항이 하나도 없다 — --dev/--test 경로를 확인한다")

    ok: list[GoldenCase] = []
    fails: list[tuple[str, str]] = []
    warns: list[tuple[str, str]] = []
    for row, split in rows:
        case, err, warn = convert(row, split)
        for w in warn:
            warns.append((row["id"], w))
        if case is None:
            fails.append((row["id"], err or "?"))
        else:
            ok.append(case)

    print(f"\n{'='*72}")
    print(f"  {len(rows)} loaded → {len(ok)} 계약 통과 · {len(fails)} FAIL")
    print(f"{'='*72}\n")

    if fails:
        print(f"🔴 스키마 FAIL {len(fails)}건")
        for cid, msg in fails[:8]:
            print(f"   [{cid}] {msg}")
        if len(fails) > 8:
            print(f"   … 외 {len(fails)-8}건 (같은 원인이면 위와 동일)")
        print()

    by_status = collections.Counter(c.status.value for c in ok)
    print("● status 분포:", dict(by_status))
    ev_total = sum(len(c.gold_evidence) for c in ok)
    print(f"● evidence {ev_total}개 (원래 문항 {len(ok)}건) — 쪼개진 비율 {ev_total/max(1,len(ok)):.2f}/case")
    print("● modality:", dict(collections.Counter(e.modality for c in ok for e in c.gold_evidence).most_common()))
    print("● match_policy:", dict(collections.Counter(e.match_policy.value for c in ok for e in c.gold_evidence).most_common()))

    # loader 가 할 일을 미리 재본다 — 실제 강제는 loader.py 로 간다
    evaluable = [c for c in ok if c.split is CaseSplit.DEV and c.status is CaseStatus.APPROVED]
    print(f"\n● 지금 평가 가능(dev · approved): {len(evaluable)}건")
    if evaluable:
        print("   type:", dict(collections.Counter(c.type for c in evaluable).most_common()))

    # 코퍼스 검증 — 어휘·근거 강도는 `corpus/` 의 정의 파일이 갖는다.
    # **통과분만 보지 않는다**: 스키마에 걸린 문항도 코퍼스 규약 위반일 수 있다
    catalog = CorpusCatalog.load(a.catalog)
    policy = EvidencePolicy.load(a.policy)
    vios = validate_cases(ok, catalog, policy)
    errs = [v for v in vios if v.severity is Severity.ERROR]
    wrns = [v for v in vios if v.severity is Severity.WARN]

    print(f"\n▲ corpus 검증 — catalog={catalog.corpus} · {len(ok)}문항")
    print(f"   ERROR {len(errs)} · WARN {len(wrns)}")
    for v in errs[:6]:
        print(f"   🔴 [{v.case_id}{'/'+v.evidence_id if v.evidence_id else ''}] {v.code}: {v.detail}")
    by_code = collections.Counter(v.code for v in wrns)
    for code, n in by_code.most_common():
        sample = next(v for v in wrns if v.code == code)
        print(f"   ▲ {code} {n}건 — 예: [{sample.case_id}] {sample.detail[:70]}")
    print(f"   안 잰 것: {len(catalog.not_checked) + len(policy.not_checked)}항목 (정의 파일 `not_checked` 참조)")

    out = a.out
    out.write_text("\n".join(c.model_dump_json(exclude_none=False) for c in ok) + "\n", encoding="utf-8")
    # ▲ 상대경로로 받으면 `relative_to(ROOT)` 가 터진다 — 인자화하면서 생긴 자리다
    shown = out.resolve()
    shown = shown.relative_to(ROOT) if shown.is_relative_to(ROOT) else shown
    print(f"\n→ {shown} ({len(ok)}건). **아직 정본이 아니다** — 검토 후 교체한다\n")


if __name__ == "__main__":
    main()
