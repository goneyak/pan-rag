"""A2 — 요청 검증. **검색을 태우기 전에 거른다.**

빈 질의가 전수 검색으로 가면 비용만 들고, 지나치게 긴 질의는 임베딩 한도를 넘어
**조용히 잘린다**(D-027 과 같은 성질). 여기서 막는 편이 싸다.

▲ **품질 지표가 아니다.** 이걸 붙여도 정답률은 안 오른다 — 그래도 있어야 하는 것은
없으면 **엉뚱한 실패가 검색 탓으로 오진**되기 때문이다.
"""
from __future__ import annotations

import re
import unicodedata

from rag.guards.base import Finding, GuardResult, Verdict

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def check_request(query: str, *, min_chars: int = 2, max_chars: int = 2000) -> GuardResult:
    """빈 질의 · 길이 · 제어문자 · 정규화를 본다."""
    r = GuardResult(guard="request",
                    checked=["empty", "length", "control_chars", "unicode_nfkc"],
                    not_checked=["언어 판별", "욕설·금칙어", "속도 제한(rate limit)",
                                 "권한·테넌시 — A3 는 아직 없다"])
    q = query or ""
    r.stats = {"chars": len(q), "stripped": len(q.strip())}

    if not q.strip():
        r.findings.append(Finding(rule="empty", verdict=Verdict.BLOCK, where="query",
                                  detail="빈 질의"))
    elif len(q.strip()) < min_chars:
        r.findings.append(Finding(rule="too_short", verdict=Verdict.BLOCK, where="query",
                                  detail=f"{len(q.strip())}자 < {min_chars}", evidence=q[:40]))
    if len(q) > max_chars:
        # 🔴 **자르지 않고 막는다.** 조용히 자르면 뒤 단계가 다른 질의를 보게 된다
        r.findings.append(Finding(rule="too_long", verdict=Verdict.BLOCK, where="query",
                                  detail=f"{len(q)}자 > {max_chars}", evidence=q[:60]))
    if CONTROL.search(q):
        r.findings.append(Finding(rule="control_chars", verdict=Verdict.WARN, where="query",
                                  detail="제어문자 포함"))
    # NFKC 로 모양이 바뀌면 전각·호환문자가 섞인 것 — 토큰이 안 맞는 원인이 된다
    if q and unicodedata.normalize("NFKC", q) != q:
        r.findings.append(Finding(rule="not_nfkc", verdict=Verdict.WARN, where="query",
                                  detail="NFKC 정규화가 필요하다 — 전각·호환문자"))

    if any(f.verdict is Verdict.BLOCK for f in r.findings):
        r.verdict = Verdict.BLOCK
    elif r.findings:
        r.verdict = Verdict.WARN
    return r
