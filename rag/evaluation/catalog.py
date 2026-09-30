"""코퍼스 정의를 읽어 `GoldenCase` 를 검증한다. **범용 코드다.**

이 모듈은 `chart_only` 도 `footnote` 도 `12자` 도 모른다. 아는 것은 **파일의 구조**뿐이다 —
"catalog 에 등록된 어휘인가" · "policy 가 정한 문턱을 넘는가". 값은 전부 코퍼스가 갖는다.

    schema (`rag/schema/case.py`)   골든 케이스가 **무엇인가**
    catalog (여기)                  이 코퍼스에서 **어휘와 근거가 규약에 맞는가**
    loader (`loader.py`)            지금 평가에 **써도 되는가** — status/split 관문

**`ValidationResult` 를 쓰지 않는 이유**: 그건 파이프라인이 제대로 돌았나를 재는 관문이고
(`rag/schema/validation.py` docstring), 여기는 **평가셋 자체가 건전한가**다. 섞으면
"검색이 나쁜 것" 과 "시험지가 잘못된 것" 을 못 가른다.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field

from rag.schema.case import CaseStatus, GoldenCase
from rag.schema.document import StrictModel


class Severity(str, Enum):
    """어휘 위반과 근거 약함은 다르다.

    `ERROR` 는 **어휘를 안 적은 것**이다 — catalog 를 고치든 문항을 고치든 사람이 정해야 한다.
    `WARN` 은 **근거가 약한 것**이다 — 문항은 유효하고, 우연 일치 위험만 기록한다.
    """

    ERROR = "error"
    WARN = "warn"


class Violation(StrictModel):
    case_id: str
    code: str                              # "unknown_type" | "short_span" | ...
    severity: Severity
    detail: str
    evidence_id: str | None = None


class CorpusCatalog(StrictModel):
    """`type_catalog.yaml` — 이 코퍼스의 어휘."""

    corpus: str
    types: dict[str, dict[str, Any]] = Field(default_factory=dict)
    modalities: dict[str, Any] = Field(default_factory=dict)
    diagnostic_tag_prefixes: dict[str, list[str]] = Field(default_factory=dict)
    description: str | None = None
    not_checked: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> CorpusCatalog:
        import yaml          # 지연 import — 파일을 읽을 때만 필요하다.
        #                      최상단에서 하면 yaml 하나 때문에 `rag.evaluation` 전체가 죽고
        #                      loader 만 쓰려는 쪽까지 막힌다 (2026-09-14 실제로 밟았다)
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def expected_answerable(self, type_: str) -> bool | None:
        """catalog 가 **확신할 때만** 값을 준다. 안 적었으면 `None` = 검사하지 않는다.

        `[실측]` 이 코퍼스의 `no_answer` 가 정확히 그 경우다 — 근거가 아예 없는 문항과
        "없음" 을 입증할 근거가 있는 문항이 한 type 에 섞여 있어 한 값으로 못 적는다.
        """
        return (self.types.get(type_) or {}).get("expected_answerable")


class EvidencePolicy(StrictModel):
    """`evidence_policy.yaml` — 이 코퍼스에서 근거가 충분히 강한가."""

    corpus: str
    span: dict[str, Any] = Field(default_factory=dict)
    anchor: dict[str, Any] = Field(default_factory=dict)
    approval: dict[str, Any] = Field(default_factory=dict)
    overrides: list[dict[str, Any]] = Field(default_factory=list)
    not_checked: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> EvidencePolicy:
        import yaml          # 지연 import — 위와 같은 이유
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def override_for(self, case_id: str, evidence_id: str) -> dict[str, Any] | None:
        for o in self.overrides:
            if o.get("case_id") == case_id and o.get("evidence_id") == evidence_id:
                return o
        return None


def _visible_len(s: str) -> int:
    """공백을 뺀 길이. 파서가 띄어쓰기를 잃거나 더하기 때문에 공백을 세면 기준이 흔들린다."""
    return len(re.sub(r"\s+", "", s or ""))


def validate_cases(
    cases: list[GoldenCase],
    catalog: CorpusCatalog,
    policy: EvidencePolicy,
) -> list[Violation]:
    """전 문항을 검사한다. **스키마에 걸린 문항도 여기 와야 한다** —
    통과분만 보면 스키마가 잡은 것이 코퍼스 검증에서 조용히 빠진다."""
    out: list[Violation] = []
    min_chars = int(policy.span.get("min_chars") or 0)
    check_unique = bool(policy.span.get("require_unique_within_corpus"))
    require_row_unique = bool(policy.anchor.get("require_row_unique"))

    for c in cases:
        # ── 어휘 ────────────────────────────────────────────────────────────
        if c.type not in catalog.types:
            out.append(Violation(case_id=c.case_id, code="unknown_type", severity=Severity.ERROR,
                                 detail=f"type={c.type!r} 이 catalog 에 없다. 어휘를 등록하거나 문항을 고친다"))
        exp = catalog.expected_answerable(c.type)
        if exp is not None and exp != c.answerable:
            out.append(Violation(case_id=c.case_id, code="answerable_conflict", severity=Severity.ERROR,
                                 detail=f"catalog 는 type={c.type} 에 answerable={exp} 를 기대하는데 문항은 {c.answerable} 이다"))

        for tag in c.diagnostic_tags:
            prefix, _, value = tag.partition(":")
            allowed = catalog.diagnostic_tag_prefixes.get(prefix)
            if allowed is None:
                out.append(Violation(case_id=c.case_id, code="unknown_tag_prefix", severity=Severity.WARN,
                                     detail=f"태그 prefix {prefix!r} 이 catalog 에 없다 ({tag!r})"))
            elif value not in allowed:
                out.append(Violation(case_id=c.case_id, code="unknown_tag_value", severity=Severity.ERROR,
                                     detail=f"{prefix} 의 값 {value!r} 이 등록 목록 {allowed} 에 없다"))

        # ── 근거 ────────────────────────────────────────────────────────────
        for e in c.gold_evidence:
            ov = policy.override_for(c.case_id, e.evidence_id) or {}

            if e.modality not in catalog.modalities:
                out.append(Violation(case_id=c.case_id, evidence_id=e.evidence_id,
                                     code="unknown_modality", severity=Severity.ERROR,
                                     detail=f"modality={e.modality!r} 이 catalog 에 없다"))

            if e.evidence_text and min_chars:
                n = _visible_len(e.evidence_text)
                if n < min_chars and not ov.get("allow_short_span"):
                    out.append(Violation(case_id=c.case_id, evidence_id=e.evidence_id,
                                         code="short_span", severity=Severity.WARN,
                                         detail=f"span {n}자 < {min_chars}자 — 우연 일치 위험: {e.evidence_text[:24]!r}"))

            if require_row_unique:
                for a in e.anchors:
                    if a.row_unique is not True:
                        out.append(Violation(case_id=c.case_id, evidence_id=e.evidence_id,
                                             code="anchor_not_row_unique", severity=Severity.WARN,
                                             detail=f"anchor label={a.label!r} 의 row_unique 가 {a.row_unique} 다"))

        # ── approved 문항의 근거 최소치 ─────────────────────────────────────
        # `against_original` · `verified_by` 는 schema 가 이미 강제한다. 여기서 다시 안 본다 —
        # 같은 규칙을 두 곳에서 집행하면 한쪽을 고쳤을 때 다른 쪽이 조용히 어긋난다
        if c.status is CaseStatus.APPROVED and c.answerable and not c.gold_evidence:
            out.append(Violation(case_id=c.case_id, code="approved_without_evidence", severity=Severity.ERROR,
                                 detail="approved · answerable 인데 gold_evidence 가 없다"))

    if check_unique:
        # 코퍼스 내 유일성은 전 판본 색인이 있어야 센다. policy 가 켜 놨는데 구현이 없으면
        # **조용히 통과**하는 것이 가장 위험하다 — 안 쟀다는 사실을 위반으로 올린다
        out.append(Violation(case_id="(전체)", code="unique_check_not_implemented", severity=Severity.WARN,
                             detail="policy 가 span 유일성 검사를 요구하지만 구현이 없다 — 이 항목은 **안 쟀다**"))
    return out
