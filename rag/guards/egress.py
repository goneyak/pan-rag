"""§11 반출 관문 — **근거 본문이 밖으로 나가기 전에 선다.**

🔴 **다른 관문과 재는 것이 다르다.** `grounding`·`citation` 은 *"답이 맞나"* 를 보고,
이건 *"무엇이 우리 손을 떠나나"* 를 본다. 답이 완벽해도 나가면 안 되는 것이 나갔으면
그 런은 실패다. 그리고 **한 번 나간 것은 되돌릴 수 없다** — 그래서 사후 감사가 아니라
생성 호출 **앞**에 선다.

## 무엇을 근거로 판정하나 — §0 이 이미 선언했다

`Governance.external_llm_allowed` 의 주석이 이 파일의 존재 이유다:
*"§9·§11 이 읽는 값이다. False 면 **반출 관문 없이는** 생성 층을 돌리지 않는다."*
계약은 서 있었고 관문이 없었다 `[2026-09-18 실측]`.

**판정은 여기서 만들지 않는다. 코퍼스가 선언하고 이 관문은 집행한다.**
그게 §0 의 규율이고(`corpus_profile` 의 *"kit 이 추측하지 않는다"* 와 같다),
여기서 휴리스틱으로 민감도를 추정하기 시작하면 **틀린 추정이 승인으로 둔갑한다.**

## 🔴 `.egress-patterns` 를 쓰지 않는 이유

그 파일은 **배포본 검사용**이다 — 코드·문서에 코퍼스 문자열이 섞였나를 `release.sh` 가 본다.
여기서 재는 것은 **근거 본문 자체**이고, 근거 본문은 곧 코퍼스라 **그 패턴에 전부 걸린다.**
같은 이름("반출")이지만 모집단이 다르다. 섞으면 관문이 항상 BLOCK 이 되고,
그러면 아무도 안 쓰고 꺼버린다 — **무력한 관문이 없는 관문보다 나쁘다.**

## 막지 않고 통과시킬 때도 기록은 남는다

`external_llm_allowed=True` 여도 confidential 이면 `WARN` 이다. 통과가 목적이 아니라
**나갔다는 사실과 그 근거(누가·언제·왜 허용했나)가 런 결과에 같이 남는 것**이 목적이다.
나중에 *"이 문서가 왜 외부로 갔나"* 를 물었을 때 답할 수 있어야 한다.
"""
from __future__ import annotations

from typing import Any

from rag.guards.base import Finding, GuardResult, Verdict

#: 이 관문이 다루는 나가는 곳. 지금은 생성(§11) 하나다 —
#: 🔴 리랭커(§9)도 같은 성질인데 **아직 안 걸었다.** `not_checked` 가 그 사실을 말한다.
DESTINATION_GENERATION = "external_llm:generation"


def _preview(s: str, n: int = 60) -> str:
    """증거는 **잘라서** 남긴다 — 관문 기록이 또 하나의 반출 경로가 되면 안 된다."""
    s = (s or "").replace("\n", " ").strip()
    return s[:n] + ("…" if len(s) > n else "")


def check_egress(query: str,
                 context: list[tuple[str, str]],
                 *,
                 governance: Any | None = None,
                 destination: str = DESTINATION_GENERATION,
                 snapshot_id: str | None = None) -> GuardResult:
    """근거가 밖으로 나가도 되나. **선언이 없으면 막는다.**

    `governance` 는 `rag.schema.snapshot.Governance`. 타입을 박지 않은 것은
    이 모듈이 스냅샷 스키마를 끌어오지 않게 하기 위해서다 —
    관문은 계약 조각 몇 개만 읽고, 그 조각이 없으면 없다고 말한다.
    """
    r = GuardResult(
        guard="egress",
        checked=["거버넌스 선언 유무", "external_llm_allowed", "민감도 등급",
                 "나가는 분량(청크·문자)"],
        not_checked=[
            "🔴 개인정보·계정·키 탐지 — 탐지기가 없다. **없는 것이 아니라 안 본 것이다**",
            "리랭커 — 이 판정은 별도 로컬 transport 경계를 인증하지 않는다",
            "임베딩 — 이 판정은 별도 로컬 transport 경계를 인증하지 않는다",
            "재식별 위험 · 목적 외 사용 — 사람이 판단할 자리다",
        ])

    chars = sum(len(t or "") for _, t in context) + len(query or "")
    r.stats = {
        "destination": destination,
        "chunks": len(context),
        "chars": chars,
        "query_chars": len(query or ""),
        "chunk_ids": [cid for cid, _ in context][:20],
        "snapshot_id": snapshot_id,
    }

    # ── ① 선언이 없으면 막는다 ──────────────────────────────────────────
    # 🔴 **"모르면 통과" 가 아니라 "모르면 차단" 이다.** 반출은 되돌릴 수 없어서
    # 다른 관문(기본 WARN)과 기본값이 반대다. 근거는 전역 §4
    # *"되돌리기 어려운 것과 밖으로 나가는 것은 먼저 확인받는다"*.
    if governance is None:
        r.verdict = Verdict.BLOCK
        r.findings.append(Finding(
            rule="no_declaration", verdict=Verdict.BLOCK, where="context",
            detail=("이 코퍼스의 거버넌스 선언이 없다 — 반출 허용 여부를 아무도 정하지 않았다. "
                    "`./run.sh snapshot` 으로 §0 을 먼저 세운다"),
            evidence=f"{len(context)}청크 · {chars:,}자가 {destination} 로 나갈 참이었다"))
        return r

    sens = getattr(getattr(governance, "sensitivity", None), "value", None)
    allowed = getattr(governance, "external_llm_allowed", None)
    stmt = getattr(governance, "statement", "") or ""
    r.stats.update({
        "sensitivity": sens,
        "external_llm_allowed": allowed,
        # 🔴 **허용 근거를 런 결과에 싣는다.** 나중에 "왜 나갔나" 를 물을 자리다
        "decided_by": getattr(governance, "decided_by", None),
        "decided_at": str(getattr(governance, "decided_at", "") or "") or None,
        "statement": _preview(stmt, 200),
    })

    # 계약이 깨진 스냅샷 — 값이 아예 없으면 선언이 없는 것과 같다
    if type(allowed) is not bool or sens not in ("public", "internal", "confidential"):
        r.verdict = Verdict.BLOCK
        r.findings.append(Finding(
            rule="declaration_incomplete", verdict=Verdict.BLOCK, where="context",
            detail="거버넌스 sensitivity 또는 external_llm_allowed 값이 유효하지 않다",
            evidence="invalid governance fields"))
        return r

    # ── ② 허용하지 않기로 했으면 막는다 ─────────────────────────────────
    if not allowed:
        r.verdict = Verdict.BLOCK
        r.findings.append(Finding(
            rule="external_llm_denied", verdict=Verdict.BLOCK, where="context",
            detail=(f"코퍼스가 외부 LLM 반출을 허용하지 않는다 (민감도 {sens}). "
                    f"선언: {_preview(stmt, 120)}"),
            evidence=f"{len(context)}청크 · {chars:,}자 차단"))
        return r

    # ── ③ 허용됐어도 confidential 이면 통과 기록을 남긴다 ───────────────
    # 🔴 **PASS 로 조용히 지나가지 않는다.** 고객사 문서가 밖으로 나간 사건은
    # 통과여도 사건이다. WARN 이라 막지는 않지만 `runs/*.jsonl` 에 남는다.
    if sens == "confidential":
        r.verdict = Verdict.WARN
        r.findings.append(Finding(
            rule="confidential_egress", verdict=Verdict.WARN, where="context",
            detail=("고객사 문서의 외부 전송이 승인되었다 (전송 성공 여부는 별도). "
                    f"허용 근거: {_preview(stmt, 120)}"),
            evidence=f"{getattr(governance, 'decided_by', '?')} · "
                     f"{getattr(governance, 'decided_at', '?')}"))
    return r


__all__ = ["check_egress", "DESTINATION_GENERATION"]
