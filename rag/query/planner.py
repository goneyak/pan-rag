"""P0-8 — Capability planner. **"이 질문을 지금 kit 로 실행해도 되나" 만 정한다** (P-067).

지금 kit 의 실행 방식은 **하나뿐이다 — top-k 순위 검색**(inventory 2026-09-28: dense·bm25·sparse·hybrid·
필터·리랭커·MMR … 전부 그 파라미터다). 그래서 이 planner 는 실행 방식을 **고르지 않는다**:

- `RETRIEVE`    — 기존 경로 그대로(FilterResolver → `ResolvedRecipe` 검색 구성 → search)
- `UNSUPPORTED` — 정답을 정하려면 **corpus 전체 집합**이 필요한 질문(전체 X 별 건수·합계·전체 순위 …).
                  top-k 일부로 전체에 대한 답을 말하면 **틀린 답이 확신 있게 나온다** — 검색·생성을 안 하고 멈춘다

🔴 **검색 구성을 소유하지 않는다.** retriever·리랭커·k 는 `ResolvedRecipe` 가 정한다(P-063) — 여기 두면 정본이 둘이 된다.
🔴 **필터를 해석하지 않는다.** 그건 `FilterResolver` 의 일이다.
🔴 **활성 규칙이 0 이면 전부 RETRIEVE** — P0-8a 의 기본이고 지금 동작과 같다. 규칙은 planner 평가 세트로
검증된 것만 켠다(P0-8b). 코어에 한국어 패턴을 박지 않는다 — 규칙은 코퍼스가 선언한다.
"""
from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class PlanMode(str, Enum):
    RETRIEVE = "RETRIEVE"
    UNSUPPORTED = "UNSUPPORTED"
    # ▲ `AGGREGATE` 등은 **없다** — 실행 primitive 가 없는 mode 를 만들면 "분류는 있는데 실행은 top-k" 가 된다


class CapabilityRule(StrictModel):
    """UNSUPPORTED 판정 규칙 하나 — **코퍼스 선언**이다.

    `status="draft"` 는 **적용하지 않는다** — 걸렸다는 사실만 plan 에 남긴다(검증 전 규칙이 실제로 막으면
    검증되지 않은 휴리스틱이 게이트가 된다). `active` 는 planner 평가 세트로 검증한 뒤에만 단다.
    """

    id: str = Field(min_length=1)
    pattern: str = Field(min_length=1)       # 정규식 — 질의 원문에 건다
    reason: str = Field(min_length=1)        # 예: "requires_exhaustive_aggregation"
    status: Literal["active", "draft"] = "draft"

    @model_validator(mode="after")
    def _compiles(self) -> CapabilityRule:
        # 깨진 정규식이 런타임에 처음 터지면 그 질의 하나가 조용히 RETRIEVE 로 새는 것보다 나쁘다 — 적재 때 선다
        try:
            re.compile(self.pattern)
        except re.error as e:
            raise ValueError(f"규칙 {self.id}: 정규식이 깨졌다 — {e}") from e
        return self


class ExecutionPlan(StrictModel):
    """질의 하나의 실행 판정. **trace 와 결과에 남는다** — 막았으면 왜 막았는지가 답만큼 중요하다."""

    mode: PlanMode
    unsupported_reason: str | None = None
    decided_by: str                          # 규칙 id · 규칙이 없으면 "no_rules" · 안 걸렸으면 "no_match"
    draft_matches: list[str] = Field(default_factory=list)   # 걸린 draft 규칙 — 적용 안 함, 검증 재료
    # 기존 FilterResolver 결과를 **보관만** 한다 — planner 가 해석하지 않는다. 8a 에서는 비어 있다
    filters: dict | None = None
    # 어느 실행 구성과 함께 쓰였나 — **참조값**. 구성을 소유하지 않는다
    resolved_hash: str | None = None

    @model_validator(mode="after")
    def _reason_iff_unsupported(self) -> ExecutionPlan:
        # 이유 없이 막으면 사용자는 왜 답이 없는지 모른다. 통과시키면서 이유를 달면 기록이 거짓이 된다
        if self.mode is PlanMode.UNSUPPORTED and not self.unsupported_reason:
            raise ValueError("UNSUPPORTED 인데 unsupported_reason 이 비었다")
        if self.mode is PlanMode.RETRIEVE and self.unsupported_reason:
            raise ValueError("RETRIEVE 인데 unsupported_reason 이 있다")
        return self


class CapabilityPlanner:
    """규칙 목록으로 질의를 판정한다. **규칙이 없으면 판정하지 않는다** — 전부 RETRIEVE, `decided_by="no_rules"`."""

    def __init__(self, rules: list[CapabilityRule] | None = None) -> None:
        self.rules = list(rules or [])
        self._compiled = [(r, re.compile(r.pattern)) for r in self.rules]

    @classmethod
    def load(cls, path: Path, *, expected_digest: str | None = None) -> CapabilityPlanner:
        """코퍼스 선언(`capability_rules:` 목록을 가진 YAML)을 읽는다.

        ▲ **파일이 없으면 규칙 0 — 선다가 아니다.** 규칙 없음은 "지금과 같게 돈다" 이고, 그 사실은 plan 의
        `decided_by="no_rules"` 로 **매 질의마다 남는다**(조용히 지나가지 않는다). 파일이 있는데 키가 틀리면 선다.
        """
        if expected_digest is None and not path.exists():
            return cls([])
        import yaml
        from rag.query.policy import read_policy
        data = yaml.safe_load(read_policy(path, expected_digest)) or {}
        if not isinstance(data, dict) or "capability_rules" not in data:
            raise ValueError(f"{path}: `capability_rules:` 목록이 없다")
        return cls([CapabilityRule(**r) for r in (data["capability_rules"] or [])])

    def plan(self, query: str, *, resolved_hash: str | None = None) -> ExecutionPlan:
        if not self.rules:
            return ExecutionPlan(mode=PlanMode.RETRIEVE, decided_by="no_rules", resolved_hash=resolved_hash)
        drafts: list[str] = []
        for rule, rx in self._compiled:
            if not rx.search(query):
                continue
            if rule.status == "active":
                # 첫 active 규칙이 정한다 — 순서는 선언 순서. 어느 규칙이 막았는지 남긴다
                return ExecutionPlan(mode=PlanMode.UNSUPPORTED, unsupported_reason=rule.reason,
                                     decided_by=rule.id, draft_matches=drafts, resolved_hash=resolved_hash)
            drafts.append(rule.id)
        return ExecutionPlan(mode=PlanMode.RETRIEVE, decided_by="no_match",
                             draft_matches=drafts, resolved_hash=resolved_hash)


__all__ = ["PlanMode", "CapabilityRule", "ExecutionPlan", "CapabilityPlanner"]
