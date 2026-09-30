"""층 사이의 관문 — `ValidationResult`.

**층이 아니라 층 사이에 끼는 것이다.** parsing·normalization·chunking·indexing·retrieval
어디서든 같은 모양으로 나온다. 그래서 Parser QA · Normalization QA · Chunk QA 를
같은 계약으로 처리할 수 있다.

이게 `EvaluationResult` 와 다른 점: 여기는 **파이프라인이 제대로 돌았나**(빈 페이지율,
띄어쓰기 소실률, 청크 길이 분포), 저기는 **검색·답변이 맞았나**(Recall@k, 충실도).
섞으면 "검색이 나쁜 게 파서 탓인지 검색 탓인지" 를 못 가른다.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class ValidationStage(str, Enum):
    """어느 층 뒤에 걸린 관문인가."""

    INTAKE = "intake"
    PARSING = "parsing"
    SELECTION = "selection"        # 파서 융합·선택이 제대로 됐나
    NORMALIZATION = "normalization"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    RETRIEVAL = "retrieval"


class ValidationStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"                  # 통과시키되 기록한다. 실험은 계속 돈다
    FAIL = "fail"                  # 여기서 멈춘다. 다음 층으로 안 넘긴다
    SKIPPED = "skipped"            # 관문을 안 돌렸다. pass 와 다르다


class ValidationCheck(StrictModel):
    """검사 한 건. 임계값을 **같이 적는다** — 값만 남기면 나중에 판정을 재현할 수 없다."""

    check: str                     # "empty_page_rate" | "hangul_space_loss_rate" | ...
    value: float | int | None      # None = 측정 실패. 0 과 다르다
    threshold: float | int | None = None
    comparator: str = "lte"        # lte | gte | eq — 무엇과 어떻게 비교했나
    passed: bool | None = None     # None = 판정 불가 (value 나 threshold 가 없다)
    note: str | None = None

    @model_validator(mode="after")
    def _judgement_needs_both(self) -> ValidationCheck:
        # 값도 기준도 없이 passed=True 를 적으면 그게 가장 위험한 거짓 통과다
        if self.passed is not None and (self.value is None or self.threshold is None):
            raise ValueError(f"{self.check}: value/threshold 없이 판정할 수 없다")
        return self


class ValidationResult(StrictModel):
    """한 관문의 결과."""

    stage: ValidationStage
    status: ValidationStatus
    run_id: str | None = None
    document_id: str | None = None     # 문서 단위 검사면 채운다. 전체 검사면 None
    checks: list[ValidationCheck] = Field(default_factory=list)
    checked_at: datetime | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _status_matches_checks(self) -> ValidationResult:
        # 검사 하나가 떨어졌는데 status=pass 면 관문이 있으나 마나다
        if self.status is ValidationStatus.SKIPPED:
            if self.checks:
                raise ValueError("skipped 인데 checks 가 있다 — 돌린 것 아닌가")
            return self
        if not self.checks:
            raise ValueError(f"stage={self.stage.value}: checks 가 비었는데 판정했다")
        failed = [c.check for c in self.checks if c.passed is False]
        if failed and self.status is ValidationStatus.PASS:
            raise ValueError(f"떨어진 검사 {failed} 가 있는데 status=pass 다")
        return self
