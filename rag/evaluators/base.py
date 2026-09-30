"""층 11-b — 답변 채점기의 계약. **무엇을 재는지 · 무엇을 못 재는지 둘 다 낸다.**"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class AnswerVerdict:
    """한 문항의 채점 결과.

    🔴 **`verdict` 와 `scorable` 을 가른다** — 규칙이 못 재는 문항(서술형)을 `wrong` 으로
    내보내면 *"틀렸다"* 와 *"안 쟀다"* 가 같아진다. 분모 0 에서 비율을 만들지 않는다.
    """

    case_id: str
    verdict: str                      # correct · partial · abstain_correct · abstain_wrong · wrong
    scorable: bool                    # 이 채점기가 판정할 수 있는 문항인가
    policy: str | None = None         # 어느 규약이 이 판정을 만들었나 (P1 · P2 · base)
    matched: tuple[str, ...] = ()     # 맞은 정답 값
    missed: tuple[str, ...] = ()      # 놓친 정답 값
    traps: tuple[str, ...] = ()       # 답에 섞인 함정값
    extra: tuple[str, ...] = ()       # 정답 외 추가 값 — **P2 에서 감점하지 않는다**
    note: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


class EvaluatorBase(Protocol):
    """부품 계약. `registry` 의 `"evaluator"` 칸을 채운다."""

    evaluator_id: str
    version: str

    def score(self, case: Any, answer: str, *, abstained: bool) -> AnswerVerdict: ...
