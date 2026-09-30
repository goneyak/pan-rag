"""골든 split 상태 체계 (P-070 · 2026-09-29) — dev / frozen_regression / heldout.

기존 12문항은 R4 튜닝·eval 에 반복 노출됐다. `heldout` 이라 부르면 거짓이다. `frozen_regression` 은
"회귀 기준으로 계속 쓰되 held-out 근거로 읽지 않는다" 를 **값으로** 남긴다.
"""
from __future__ import annotations

import json

import pytest

from rag.evaluation.loader import load_golden
from rag.schema.case import CaseSplit, CaseStatus


def _case(cid, split, status="reviewed"):
    return {"case_id": cid, "split": split, "status": status, "query": "q", "type": "no_answer", "answerable": False,
            "expected_answer": "a", "gold_evidence": [], "diagnostic_tags": [], "extra": {}}


def _write(tmp_path, rows):
    p = tmp_path / "g.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_dev_read_includes_frozen_regression_and_marks_it(tmp_path):
    p = _write(tmp_path, [_case("a", "dev"), _case("b", "frozen_regression"), _case("c", "heldout")])
    r = load_golden(p, split=CaseSplit.DEV, min_status=CaseStatus.REVIEWED)
    assert {c.case_id for c in r.cases} == {"a", "b"}
    assert r.frozen_regression == 1
    assert "held-out 근거가 아니다" in r.summary()


def test_frozen_regression_alone_can_be_selected(tmp_path):
    p = _write(tmp_path, [_case("a", "dev"), _case("b", "frozen_regression")])
    r = load_golden(p, split=CaseSplit.FROZEN_REGRESSION, min_status=CaseStatus.REVIEWED)
    assert [c.case_id for c in r.cases] == ["b"]


def test_heldout_stays_sealed(tmp_path):
    p = _write(tmp_path, [_case("c", "heldout")])
    with pytest.raises(PermissionError):
        load_golden(p, split=CaseSplit.HELDOUT, min_status=CaseStatus.REVIEWED)
