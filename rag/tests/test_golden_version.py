"""골든셋 **판** — RUNBOOK §6 게이트.

    🔴 골든셋은 불변이 아니라 판을 갖는다. gold 주석이 틀리면 고쳐야 한다.
       금지되는 것은 수정이 아니라 **판을 안 올리고 고치는 것**이다.
    🔴 런 결과에 골든셋 판을 싣는다. 없으면 어느 run 끼리 비교 가능한지 알 수 없다.

**라벨이 아니라 해시가 판정 근거다** — 라벨은 사람이 쓰므로 안 올릴 수 있지만
해시는 고치는 순간 바뀐다.
"""

from __future__ import annotations

import json

from rag.evaluation.loader import load_golden
from rag.evaluation.retrieval import score_cases
from rag.schema.case import CaseSplit, CaseStatus


def write_golden(p, cases: list[dict], *, version: str | None = None):
    p.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases), encoding="utf-8")
    if version is not None:
        p.with_suffix(p.suffix + ".version").write_text(version, encoding="utf-8")
    return p


# ▲ 스키마가 강하다 — `approved · answerable` 이면 **`gold_evidence` 가 필수**다.
# 여기서 재는 것은 판(version)이지만, 문항 자체는 진짜 계약을 통과해야 한다
CASE = {"case_id": "c1", "query": "질문", "type": "doc-hit",
        "split": "dev", "status": "approved", "answerable": True,
        "gold_evidence": [{"evidence_id": "e1", "source_document_id": "D1",
                           "modality": "prose", "evidence_text": "근거 문장",
                           "locator": {"page_start": 1},
                           "match_policy": "span"}],
        # 🔴 스키마가 **원본 대조 기록을 강제한다** — `approved` 는 annotation maturity 이고
        # 근거의 출처(provenance)와 다르다. FIELD-NOTES §6 이 아쉬워한 구멍
        # (*"heldout 20 중 11건에 원본 대조 기록이 없었다"*)을 계약으로 막아둔 것이다
        "verification": {"against_original": True, "verified_by": "test"}}


def test_hash_changes_when_content_changes(tmp_path):
    """🔴 **판을 안 올리고 고치면 해시가 그걸 드러낸다.**"""
    a = write_golden(tmp_path / "g.jsonl", [CASE], version="v1.0")
    h1 = load_golden(a, min_status=CaseStatus.APPROVED).golden_hash

    edited = {**CASE, "query": "몰래 고친 질문"}
    write_golden(a, [edited], version="v1.0")          # 라벨은 그대로 둔 채 내용만 고친다
    r2 = load_golden(a, min_status=CaseStatus.APPROVED)
    assert r2.golden_version == "v1.0"                  # 라벨은 안 올랐다
    assert r2.golden_hash != h1                         # 🔴 해시는 바뀐다


def test_undeclared_version_is_none_not_empty(tmp_path):
    """🔴 *"판이 선언되지 않았다"* 와 *"판이 v0 이다"* 는 다르다. 빈 문자열로 뭉개지 않는다."""
    a = write_golden(tmp_path / "g.jsonl", [CASE])       # .version 파일 없음
    r = load_golden(a, min_status=CaseStatus.APPROVED)
    assert r.golden_version is None
    assert r.golden_hash and r.golden_hash.startswith("sha256:")


def test_run_result_carries_the_version(tmp_path):
    """게이트의 문장 그대로 — **런 결과에 판이 실린다.**"""
    a = write_golden(tmp_path / "g.jsonl", [CASE], version="v1.0")
    loaded = load_golden(a, split=CaseSplit.DEV, min_status=CaseStatus.APPROVED)
    run = score_cases(loaded.cases, lambda q, k: [],
                      golden_hash=loaded.golden_hash,
                      golden_version=loaded.golden_version)
    assert run.golden_version == "v1.0"
    assert run.golden_hash == loaded.golden_hash


def test_run_without_a_golden_says_so(tmp_path):
    """판을 안 넘기면 `None` 이다 — **비교 가능성을 모른다**는 뜻이고, 그게 기록돼야 한다."""
    run = score_cases([], lambda q, k: [])
    assert run.golden_hash is None and run.golden_version is None


def test_run_result_exposes_everything_the_sidecar_needs():
    """🔴 **메모리에만 있는 판은 없는 판이다** `[실측 2026-09-17]`.

    P-028 이 `RunResult` 에 판을 실었는데 **디스크에 남는 것에는 없었다** —
    `runs/*.jsonl` 은 case 행이고 `.spec.json` 사이드카에도 안 들어갔다.
    RUNBOOK §6 게이트가 *"`runs/*.jsonl` 의 `golden_version`"* 을 재라는데
    **잴 것이 없었다.** 고리가 절반만 닫혀 있었다.

    ▲ 여기서는 **사이드카가 쓸 값이 `RunResult` 에서 실제로 나오는지**만 잰다 —
    쓰는 쪽(`runners/eval_run.py`)은 러너라 테스트가 import 하지 않는다.
    그래서 이 테스트가 통과해도 **러너가 안 쓰면 여전히 안 남는다**(그게 원래 결함이었다).
    """
    run = score_cases([], lambda q, k: [],
                      golden_hash="sha256:abc", golden_version="v1.0",
                      allowances=["느슨하게 열었다"])
    payload = {"_golden_version": run.golden_version,
               "_golden_hash": run.golden_hash,
               "_allowances": list(run.allowances)}
    assert payload == {"_golden_version": "v1.0", "_golden_hash": "sha256:abc",
                       "_allowances": ["느슨하게 열었다"]}
