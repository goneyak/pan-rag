"""§11 반출 관문의 계약 (`rag/guards/egress.py`).

**무엇을 재는가** — *"나가도 되나"* 의 판정이지 *"답이 맞나"* 가 아니다.
🔴 **다른 관문과 기본값이 반대다.** 나머지는 확신이 없으면 통과(WARN)시키는데
이건 확신이 없으면 막는다(BLOCK) — 반출은 되돌릴 수 없다.

▲ 여기서 재지 않는 것: 실제로 외부로 안 나갔는지. 그건 배선(`runner.py`)의 몫이고
`test_runner_egress_wiring` 이 본다. 이 파일은 **판정만** 본다.
"""
from __future__ import annotations

from datetime import date

import pytest

from rag.guards import DESTINATION_GENERATION, check_egress
from rag.guards.base import Verdict
from rag.schema.snapshot import Governance, Sensitivity

CTX = [("c1", "표: 구독 비중 33.0%"), ("c2", "본문: 회원 수는 2,257만 명")]


def gov(sens: Sensitivity, allowed: bool, stmt: str = "실험 목적이라 근거 본문의 외부 전송을 허용한다") -> Governance:
    return Governance(sensitivity=sens, external_llm_allowed=allowed, statement=stmt,
                      decided_by="고은", decided_at=date(2026, 9, 18))


def test_no_declaration_blocks(  ):
    """🔴 **선언이 없으면 막는다.** 이게 이 관문의 존재 이유다 —
    아무도 정하지 않은 상태에서 고객사 문서가 나가는 것이 가장 나쁜 실패다."""
    r = check_egress("질의", CTX, governance=None)
    assert r.verdict is Verdict.BLOCK and r.blocked
    assert [f.rule for f in r.findings] == ["no_declaration"]
    # 무엇이 나갈 뻔했는지가 증거에 남아야 다음 사람이 규모를 안다
    assert "2청크" in r.findings[0].evidence


def test_denied_blocks():
    """코퍼스가 허용하지 않기로 했으면 막는다. **선언이 곧 집행이 된다.**"""
    r = check_egress("질의", CTX, governance=gov(Sensitivity.CONFIDENTIAL, False))
    assert r.verdict is Verdict.BLOCK
    assert [f.rule for f in r.findings] == ["external_llm_denied"]


def test_confidential_allowed_warns_and_records_why():
    """🔴 **허용돼도 조용히 지나가지 않는다.** 고객사 문서가 나간 것은 통과여도 사건이다.
    `runs/*.jsonl` 에 *"왜 허용됐나"* 가 같이 남아야 나중에 답할 수 있다."""
    g = gov(Sensitivity.CONFIDENTIAL, True)
    r = check_egress("질의", CTX, governance=g)
    assert r.verdict is Verdict.WARN and not r.blocked
    assert [f.rule for f in r.findings] == ["confidential_egress"]
    assert r.stats["decided_by"] == "고은"
    assert r.stats["decided_at"] == "2026-09-18"
    assert "허용한다" in r.stats["statement"]


def test_public_allowed_passes_quietly():
    """공개 문서는 통과다. **모든 것을 경고하면 경고가 무의미해진다.**"""
    r = check_egress("질의", CTX, governance=gov(Sensitivity.PUBLIC, True))
    assert r.verdict is Verdict.PASS and not r.findings


def test_incomplete_declaration_blocks():
    """값이 비면 선언이 없는 것과 같다. **반쯤 선언된 것을 허용으로 읽지 않는다.**"""
    class Half:                      # 계약이 깨진 스냅샷을 흉내낸다
        sensitivity = None
        external_llm_allowed = None
    r = check_egress("질의", CTX, governance=Half())
    assert r.verdict is Verdict.BLOCK
    assert [f.rule for f in r.findings] == ["declaration_incomplete"]


def test_stats_say_what_would_leave():
    """🔴 **분량이 기록된다.** 막든 통과시키든 *무엇이 얼마나* 나가려 했는지가 남는다."""
    r = check_egress("질의12345", CTX, governance=gov(Sensitivity.INTERNAL, True))
    assert r.stats["chunks"] == 2
    assert r.stats["chars"] == sum(len(t) for _, t in CTX) + len("질의12345")
    assert r.stats["chunk_ids"] == ["c1", "c2"]
    assert r.stats["destination"] == DESTINATION_GENERATION


def test_not_checked_is_not_empty():
    """🔴 **검사를 붙였다는 사실이 안전의 증거가 되면 그때부터 더 위험하다**(전역 §5).
    개인정보 탐지기도 리랭커 반출도 아직 없다 — 그 사실이 결과에 있어야 한다."""
    r = check_egress("질의", CTX, governance=gov(Sensitivity.PUBLIC, True))
    assert r.not_checked, "못 본 것을 밝히지 않으면 이 관문이 거짓 보증이 된다"
    joined = " ".join(r.not_checked)
    assert "개인정보" in joined and "리랭커" in joined and "임베딩" in joined


def test_evidence_is_truncated():
    """관문 기록이 **또 하나의 반출 경로**가 되면 안 된다 — 증거는 잘라서 남긴다."""
    long_ctx = [("c1", "가" * 5000)]
    r = check_egress("", long_ctx, governance=gov(Sensitivity.CONFIDENTIAL, True))
    for f in r.findings:
        assert len(f.evidence) < 400 and len(f.detail) < 400
    assert r.stats["chars"] == 5000        # 분량은 정확히 센다 — 내용만 안 싣는다


@pytest.mark.parametrize("sens,allowed,expected", [
    (Sensitivity.PUBLIC, True, Verdict.PASS),
    (Sensitivity.INTERNAL, True, Verdict.PASS),
    (Sensitivity.CONFIDENTIAL, True, Verdict.WARN),
    (Sensitivity.PUBLIC, False, Verdict.BLOCK),
    (Sensitivity.INTERNAL, False, Verdict.BLOCK),
    (Sensitivity.CONFIDENTIAL, False, Verdict.BLOCK),
])
def test_verdict_matrix(sens, allowed, expected):
    """판정표를 통째로 고정한다 — **나중에 한 칸만 조용히 느슨해지는 것**을 막는다."""
    assert check_egress("q", CTX, governance=gov(sens, allowed)).verdict is expected
