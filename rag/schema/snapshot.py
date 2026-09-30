"""층 0 — **"같은 코퍼스"를 못박는 계약** (RUNBOOK §0).

**왜 이게 §1 보다 먼저인가** — 코퍼스가 조용히 바뀌면 **모든 run 비교가 무효**다.
그런데 그 변화는 에러로 드러나지 않는다: 파일 하나가 갱신본으로 교체되고, 판 하나가
추가되고, 같은 이름의 다른 파일이 들어온다.

🔴 **파일명을 신뢰하지 않는다.** 같은 이름이 다른 내용일 수 있고, 다른 이름이 같은 내용일
수 있다. 동일성은 **내용 해시**가 판정한다.

🔴 **`snapshot_id` 는 내용에서 파생된다 — 사람이 정하지 않는다.** 파일 해시들을 정렬해
다시 해시한 값이다. 그래서 **위조할 수 없고**, 파일이 하나라도 바뀌면 id 가 바뀐다.
골든셋의 `golden_hash` 와 같은 규율이다 (P-028) — *라벨은 사람용, 정체는 해시*.

🔴 **민감도를 여기서 정한다.** 근거 본문은 §9(리랭킹)·§11(생성)에서 외부로 나간다.
**뒤에서 정하면 이미 나가 있다.** 그래서 `statement` 가 **빈 문자열이면 모델이 만들어지지
않는다** — "정하지 않았다" 를 통과시키지 않는 것이 이 층의 일이다.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import Enum

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class Sensitivity(str, Enum):
    """코퍼스의 민감도. **판정이 아니라 선언이다** — 사람이 정하고 여기 적는다."""

    PUBLIC = "public"              # 공개 문서. 누구나 볼 수 있다
    INTERNAL = "internal"          # 사내 문서
    CONFIDENTIAL = "confidential"  # 고객사 문서. 반출 제약이 붙는다


class Governance(StrictModel):
    """거버넌스 — **문장으로 남긴다.** 값만 있으면 다음 사람이 왜 그런지 모른다."""

    sensitivity: Sensitivity
    # 🔴 **§9·§11 이 읽는 값이다.** False 면 반출 관문 없이는 생성 층을 돌리지 않는다
    external_llm_allowed: bool
    statement: str = Field(min_length=1)   # 사람이 읽는 한 문장. **비면 모델이 안 만들어진다**
    decided_by: str = Field(min_length=1)  # 누가 정했나 — 나중에 되물을 자리
    decided_at: date
    retention: str | None = None           # 보존 기간. 정한 게 없으면 None (빈 문자열과 다르다)
    audience: str | None = None            # 누가 볼 수 있나

    @model_validator(mode="after")
    def _external_needs_reason(self) -> Governance:
        # 🔴 고객사 문서를 외부로 내보내기로 했다면 **그 사실이 문장에 있어야 한다.**
        # 값만 True 로 두고 문장이 침묵하면, 다음 사람은 실수로 켜진 것과 구분할 수 없다
        if (self.sensitivity is Sensitivity.CONFIDENTIAL
                and self.external_llm_allowed
                and len(self.statement) < 20):
            raise ValueError(
                "confidential 코퍼스를 external_llm_allowed=True 로 두려면 "
                "statement 에 그 결정을 적는다 — 값만으로는 실수와 구분되지 않는다")
        return self


class SourceFile(StrictModel):
    """스냅샷에 든 파일 하나. **경로가 아니라 해시가 정체다.**"""

    source_id: str = Field(min_length=1)    # 코퍼스가 정한 식별자 (보통 파일명 stem)
    path: str = Field(min_length=1)         # 코퍼스 기준 상대경로. **기록이지 정체가 아니다**
    content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class SourceSnapshot(StrictModel):
    """층 0 — 코퍼스 스냅샷 하나.

    **런 결과에 `source_snapshot_id` 가 실려야** 어느 run 끼리 비교 가능한지 알 수 있다
    (RUNBOOK §0 게이트). 골든셋 판(`golden_version`)이 하는 일과 같은 계열이다.
    """

    source_snapshot_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    corpus_version: str = Field(min_length=1)   # 사람이 읽는 판 라벨. 정체는 id 다
    acquisition_timestamp: datetime
    files: list[SourceFile] = Field(min_length=1)
    governance: Governance

    @model_validator(mode="after")
    def _id_matches_content(self) -> SourceSnapshot:
        # 🔴 **id 를 손으로 바꿔 끼울 수 없게 한다.** 내용과 안 맞으면 그 자리에서 터뜨린다 —
        # 사후 감사로 때우면 이미 그 id 로 런 결과가 쌓인 뒤다
        want = derive_snapshot_id(self.files)
        if self.source_snapshot_id != want:
            raise ValueError(
                f"source_snapshot_id 가 내용과 안 맞는다 — 선언 {self.source_snapshot_id} "
                f"· 계산 {want}. 파일이 바뀌었으면 스냅샷을 다시 만든다")
        ids = [f.source_id for f in self.files]
        if len(set(ids)) != len(ids):
            raise ValueError(f"source_id 가 중복이다 — {sorted(ids)}")
        return self


def derive_snapshot_id(files: list[SourceFile]) -> str:
    """파일 해시들에서 스냅샷 id 를 **파생**한다.

    **정렬해서 넣는다** — 파일을 넘긴 순서가 id 를 바꾸면 같은 코퍼스가 두 id 를 갖게 된다.
    `source_id` 를 같이 넣는 이유: 내용이 같고 이름만 다른 두 코퍼스는 **다른 코퍼스**다.
    """
    h = hashlib.sha256()
    for f in sorted(files, key=lambda x: x.source_id):
        h.update(f.source_id.encode("utf-8"))
        h.update(b"\0")
        h.update(f.content_hash.encode("utf-8"))
        h.update(b"\n")
    return f"sha256:{h.hexdigest()}"


def file_hash(data: bytes) -> str:
    """파일 내용 해시. **경로가 아니라 바이트를 본다.**"""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


__all__ = ["Sensitivity", "Governance", "SourceFile", "SourceSnapshot",
           "derive_snapshot_id", "file_hash"]
