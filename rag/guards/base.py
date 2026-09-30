"""관문(guard) — **막거나, 못 막으면 그 사실을 남긴다.**

🔴 **조용히 통과시키지 않는다.** 이 층의 실패 방식은 하나다 —
*"검사를 붙였는데 아무것도 안 걸렀다"* 와 *"검사가 고장나서 다 통과했다"* 가
구별되지 않는 것. 그래서 모든 검사는 **검사했다는 사실과 무엇을 봤는지**를 같이 낸다.

세 가지 판정만 쓴다. `warn` 이 있는 이유는 **차단이 비대칭이라서**다 —
막으면 정상 요청까지 죽고, 안 막으면 나쁜 것이 지나간다. 확신이 없으면 `warn` 이다.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from rag.schema.document import StrictModel


class Verdict(str, Enum):
    PASS = "pass"     # 통과
    WARN = "warn"     # 의심 — 막지 않되 결과에 단서를 붙인다
    BLOCK = "block"   # 차단


class Finding(StrictModel):
    """걸린 것 하나. **무엇이 어디서 왜** 걸렸는지가 다 있어야 다음 사람이 고칠 수 있다."""

    rule: str
    verdict: Verdict
    where: str = ""            # "query" | "context:<chunk_id>" | "answer"
    detail: str = ""
    evidence: str = ""         # 실제로 걸린 문자열 조각 (잘라서)


class GuardResult(StrictModel):
    """관문 하나의 결과. **`checked` 가 핵심이다** — 안 본 것과 보고 통과시킨 것은 다르다."""

    guard: str
    verdict: Verdict = Verdict.PASS
    checked: list[str] = []            # 무엇을 검사했나
    not_checked: list[str] = []        # 🔴 **못 본 것을 밝힌다**
    findings: list[Finding] = []
    stats: dict[str, Any] = {}

    @property
    def blocked(self) -> bool:
        return self.verdict is Verdict.BLOCK
