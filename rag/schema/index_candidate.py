"""색인 입력의 **단일 진입점** (P0-1).

🔴 **`IndexCandidate` 없이는 색인하지 않는다.**

**왜 필요했나** `[실측 2026-09-28]` — `DescriptionEnricher`·`RulesEligibility` 는 있는데
**생산 색인 경로가 그것을 부르지 않았다.** 호출부는 정의·테스트·`runners/loss.py`(진단)뿐이고
`MemoryDenseIndex.plan()` 은 `len(content) > max_chars` **한 줄만** 봤다.
⇒ *"검색 대상이 아닌 표현이 실수로 색인에 들어간다"* 가 **구조적으로 가능한 상태**였다.
README 는 그걸 *"풀렸다"* 고 적고 있었다 (거짓 계약 · P-060).

**핵심 규율 둘**

1. 🔴 **`eligible: bool` 필드를 두지 않는다.** candidate 의 **존재 자체가 허용 표시**다.
   `if eligibility.indexable:` 을 구현자가 기억해야 하는 구조는 언젠가 또 빠뜨린다.
2. 🔴 **적격성과 backend 수용은 다른 질문이다.**
   *"이 표현을 검색 대상으로 삼아도 되는가"* ↔ *"이 backend 가 물리적으로 받을 수 있는가"*.
   3,272자 표가 그 차이다 — **검색 가치는 있고 한도는 넘는다.**
   합치면 의미가 망가진다 ⇒ `BackendPlanDecision` 이 따로 있다.

설계 정본은 `knowledge/index-candidate-contract.md` 다.
"""
from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Literal

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


def content_sha256(text: str) -> str:
    """내용 해시. **표현이 바뀌었나**를 재는 축이다 — 모델 축과 섞지 않는다."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class IndexCandidate(StrictModel):
    """색인에 들어갈 수 있는 것 하나. **적격 판정을 통과했다는 증명을 자기가 든다.**

    🔴 **1 Chunk → N Candidate 다.** 같은 청크에서 본문·도표 설명·표 직렬화·행 표현·요약이
    각각 나올 수 있다. 그래서 `chunk_id` 하나로 식별하지 않는다.
    """

    candidate_id: str
    # 🔴 **결정적이다.** `candidate_id_for()` 가 만든다 — 손으로 넣지 않는다

    chunk_id: str
    representation_id: str
    # 🔴 **필수다.** 청크 본문도 `kind=raw` 표현으로 감싸서 들어온다 (설계 §6 Phase 1) —
    # 본문만 특례로 두면 *"표현을 거치지 않는 경로"* 가 남고, 그게 지금 고치는 결함이다

    representation_kind: str
    # ▲ **여기서는 `str` 로 받는다** — candidate 는 kind 를 판정하지 않고 실어 나른다.
    # 정본 enum(`RepresentationKind`)은 `ChunkRepresentation` 이 갖는다 (결정 §11-1)

    content: str = Field(min_length=1)
    # 🔴 빈 내용을 candidate 로 만들지 않는다. 그건 `EligibilityOutcome` 이 가를 일이다

    source_kind: Literal["source", "generated", "derived"]
    # `ChunkRepresentation.generated` 에서 **파생된다** — 손으로 다시 정하지 않는다

    source_element_ids: list[str] = Field(min_length=1)
    # 🔴 **인용이 돌아갈 자리.** 생성문이 검색에 걸려도 인용은 원본 element 를 가리킨다.
    # 이름을 `ChunkRepresentation` 과 **같게 둔다** — 같은 것을 두 이름으로 부르지 않는다

    locator_refs: list[str] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)
    # ▲ **여기서 해석하지 않는다.** `base_n`·`metric_basis` 같은 것을 1급 필드로 올리면
    # 다음 코퍼스에서 또 올리게 된다 — 일반화는 P0-7 `Attribute` 가 한다

    representation_version: str
    content_sha256: str

    eligibility_id: str
    eligibility_version: str
    # 🔴 **어느 판정이 이 candidate 를 통과시켰나.** *"판정을 거쳤다"* 를
    # **candidate 자신이 증명한다.** 런타임 검사로만 지키면 그건 다시 감사다

    @model_validator(mode="after")
    def _hash_matches(self) -> IndexCandidate:
        want = content_sha256(self.content)
        if self.content_sha256 != want:
            raise ValueError(
                f"{self.candidate_id}: content_sha256 가 내용과 다르다 — "
                f"{self.content_sha256} != {want}. **내용을 고치면 해시도 올린다**")
        return self

    @model_validator(mode="after")
    def _generated_needs_source(self) -> IndexCandidate:
        # 🔴 생성물이 원본을 못 가리키면 *"검색은 됐는데 문서 어디인지 못 댄다"* 가 된다.
        # `min_length=1` 이 이미 막지만, **왜 막는지**를 여기 남긴다
        if self.source_kind == "generated" and not self.source_element_ids:
            raise ValueError(f"{self.candidate_id}: 생성 표현인데 source_element_ids 가 비었다")
        return self


def candidate_id_for(chunk_id: str, representation_id: str,
                     representation_version: str, content_hash: str) -> str:
    """결정적 id. **같은 입력이면 항상 같다.**

    🔴 **모델 축을 넣지 않는다** — 이 저장소엔 이미 임베딩 identity 가 있다
    (`cache_key`·`input_hash`·`model_digest`). 넣으면 *"표현이 바뀌었나"* 와
    *"모델이 바뀌었나"* 가 **한 수에 뭉개진다** — `indexable=False` 사고와 같은 종류다.

    | 축 | 무엇을 식별하나 | 바뀌면 |
    |---|---|---|
    | `candidate_id` | 무엇을 색인하려 하나 (모델 무관) | 재임베딩·retire 대상 판정 |
    | `cache_key`·`input_hash` | 어느 모델로 무엇을 임베딩했나 | 캐시 히트 여부 |
    """
    raw = "\x00".join((chunk_id, representation_id, representation_version, content_hash))
    return "cand:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class BackendOutcome(str, Enum):
    """🔴 **적격성이 아니다.** *"이 backend 가 물리적으로 받을 수 있는가"* 다."""

    ACCEPTED = "accepted"
    REJECTED_BY_BACKEND = "rejected_by_backend"   # payload 상한 · 차원 · 메타 타입
    ERROR = "error"                               # 판정 자체가 실패했다


class BackendPlanDecision(StrictModel):
    """backend 수용 판정 하나. **candidate 가 만들어진 뒤에 내려진다.**

    ▲ 이게 없으면 *"적격했는데 backend 가 거부한 것"* 이 **어디에도 안 세어진다** —
    그러면 *"candidate 수 = 색인 수"* 회계가 조용히 깨진다 (설계 §13).
    """

    candidate_id: str
    outcome: BackendOutcome
    reason: str = Field(min_length=1)
    # 🔴 사유를 필수로 둔다 — `ChunkEligibility` 와 같은 이유다.
    # 사유가 없으면 다음 사람이 *"버그인가 한도인가"* 를 못 가른다

    backend_id: str
    backend_version: str = "1"
    detail: dict[str, Any] = Field(default_factory=dict)
    # ▲ 사람이 보는 부가 정보다. **판정에 쓰지 않는다**
