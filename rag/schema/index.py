"""층 5 — `IndexedChunk`. **최소만 고정한다.**

벡터 저장소를 아직 안 골랐다 (PLAN §5: 지금은 인메모리로 족하다).
지금 저장소 고유 필드를 박으면 고를 때 스키마를 갈아야 한다. 그래서
"어느 저장소를 쓰든 반드시 필요한 것" 만 둔다.

**0.4.0 에서 표현(representation)을 복수로 열었다** (D-019) — 한 청크에 벡터가 여럿일 수 있다
(원문 · 요약 · 생성 질문). multi-vector 는 청킹 축이 아니라 **표현·색인 축**이다.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class RepresentationKind(str, Enum):
    """무엇을 임베딩했나."""

    RAW = "raw"              # 청크 본문 그대로
    SUMMARY = "summary"      # 요약 — **생성물이다**
    QUESTION = "question"    # 이 청크가 답할 수 있는 질문 — **생성물이다**
    TITLE = "title"          # 제목·캡션만
    CUSTOM = "custom"


class IndexedRepresentation(StrictModel):
    """한 청크의 표현 하나 = 벡터 하나."""

    representation_id: str
    kind: RepresentationKind
    vector_ref: str                      # "qdrant://econ_v1/points/42" — 본체는 담지 않는다
    model_id: str                        # ★ 해결된 태그. `bge-m3` 아니라 `bge-m3:latest` (D-006)
    model_digest: str | None = None
    dim: int = Field(ge=1)
    source_hash: str
    # 이 표현을 만든 **입력 텍스트의 해시.** 캐시 키의 일부이고(D-014 ②),
    # 청크 본문이 바뀌었는지를 벡터를 안 열고 판정할 수 있게 한다

    generated: bool = False
    # ★ **원문인가 생성물인가.** summary·question 은 문서에 없는 문장이다.
    # 표시 안 하면 요약본이 검색돼 원문인 척 인용된다 — D-015 에서 막은 문제의 재발
    generated_by: str | None = None      # "llm/databricks-claude-sonnet-4-5" 등
    generation_config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _generated_needs_source(self) -> IndexedRepresentation:
        if self.generated and not self.generated_by:
            raise ValueError(f"{self.representation_id}: 생성물이면 generated_by 를 밝힌다")
        if not self.generated and self.generated_by:
            raise ValueError(f"{self.representation_id}: generated=False 인데 generated_by 가 있다")
        if self.kind in (RepresentationKind.SUMMARY, RepresentationKind.QUESTION) and not self.generated:
            raise ValueError(f"{self.representation_id}: {self.kind.value} 는 생성물이다")
        return self


class IndexedChunk(StrictModel):
    """색인된 청크. **벡터 본체는 담지 않는다** — 참조만.

    벡터를 여기 담으면 이 객체를 로그·JSONL 로 남길 수 없다(1024차원 × 청크 수).
    CLAUDE.md 규칙: 원문과 채점을 한 테이블에 섞지 않는다.
    """

    chunk_id: str
    index_id: str                         # "econ_v1_bgem3" — 실험 사이 격리 단위

    representations: list[IndexedRepresentation] = Field(default_factory=list)
    sparse_terms_ref: str | None = None   # "bm25://econ_v1/doc/42" — 표현 개념이 없다

    filterable: dict[str, Any] = Field(default_factory=dict)
    # **저장소가 인덱싱해야 하는 필드를 명시한다.** 여기 올라온 것만 필터가 걸린다 —
    # metadata 와 가르는 기준이 이것이다. 예: edition · doc_type · element_type · lane

    indexed_at: datetime | None = None

    @model_validator(mode="after")
    def _at_least_one_index(self) -> IndexedChunk:
        # 둘 다 없으면 색인된 게 아니다. 조용히 검색 안 되는 청크가 생긴다
        if not self.representations and not self.sparse_terms_ref:
            raise ValueError(f"{self.chunk_id}: 표현도 sparse 도 없다 — 미색인")
        return self

    @model_validator(mode="after")
    def _representation_ids_unique(self) -> IndexedChunk:
        ids = [r.representation_id for r in self.representations]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.chunk_id}: representation_id 가 중복된다")
        return self
