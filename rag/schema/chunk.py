"""층 4 — `Chunk`. 검색 단위.

두 가지가 제안된 최소 스키마와 다르다:

1. **`page` 가 스칼라가 아니라 `Span`** — 청크는 페이지를 넘어간다. `page: 12` 로는
   7~8쪽에 걸친 청크의 근거 위치를 가리킬 수 없다.
2. **`chunker_config` 가 청크에 박힌다** — 레인마다 설정 축이 다르므로(PLAN §4②)
   "이 청크가 어떤 규칙으로 잘렸나" 를 청크 자신이 들고 있어야 실험 비교가 된다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any, Literal

from pydantic import Field, model_validator

from rag.schema.document import FacetedModel, StrictModel
from rag.schema.element import ElementType, Lane, Region
from rag.schema.locator import Locator


class Span(StrictModel):
    """청크가 원문에서 차지하는 범위. 인용·하이라이트의 근거다.

    **P-064 의 `LocatorRange` 가 이것이다** — 한 unit 안의 두 끝점. 필드는 옛 이름(`page_start`·
    `page_end`·`external_ref`)을 그대로 둔다: JSON 모양이 바뀌면 청크 artifact 가 바뀌고, 그러면
    frozen R4 대조가 흔들린다. 의미는 `start`/`end` 뷰로 읽는다 — `page_*` 는 이름만 page 이고
    실제로는 **unit 단위의 정수 순번**이다. 범위를 새로 만들 때는 `from_locators()` 를 쓴다.
    """

    unit: str = "page"                    # page | slide | sheet | turn | node | ...
    # `NormalizedElement.unit` 이 그대로 올라온다. 🔴 **unit 이 다른 span 은 비교·병합하지 않는다**
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    # unit 단위의 정수 순번. None = 정수 순서가 없는 포맷. 그때 external_ref 가 위치를 갖는다
    external_ref: str | None = None       # 코퍼스별 자유 형식. 예: "turn:184-191", "clause:3.2"
    regions: list[Region] = Field(default_factory=list)    # 3f — 옛 `bboxes`
    # 비어 있을 수 있다 — 좌표를 안 주는 파서(pypdf)에서 온 청크. 쪽 단위까지만 가리킨다

    @model_validator(mode="after")
    def _ordered_and_consistent(self) -> Span:
        # ▲ 셋 다 비어도 **통과한다** (P-064 ⑥ · 3d) — 위치 없는 element 만으로 된 청크다.
        # 전에는 여기서 거부했고, 그래서 위치 없는 element 가 층 3 에서 막혀야 했다. 인용은
        # "위치 미상" 으로 떨어진다(`context/citation.py`). 지어낸 쪽 번호보다 낫다
        if self.page_start is not None and self.page_end is not None and self.page_start > self.page_end:
            raise ValueError(f"page_start({self.page_start}) > page_end({self.page_end})")
        # 좌표가 선언한 범위 밖을 가리키면 하이라이트가 엉뚱한 쪽을 연다.
        # 좌표가 있는데 순번이 없으면 그 검사 자체가 불가능하다 — 조용히 넘기지 않는다
        if self.regions and (self.page_start is None or self.page_end is None):
            raise ValueError("Span: 좌표(region)가 있는데 page_start/page_end 가 비었다 — 범위를 검사할 수 없다")
        for r in self.regions:
            if not (self.page_start <= r.locator.index <= self.page_end):
                raise ValueError(
                    # 렌더러(`context/citation.py`)는 이 모듈을 import 하므로 여기선 unit 을 직접 밝힌다
                    f"region {r.locator.unit} {r.locator.index} 가 span({self.unit}) "
                    f"{self.page_start}~{self.page_end} 밖이다"
                )
        return self

    # ── Locator 뷰 (P-064 · 3b) — 필드를 안 바꾸고 의미만 드러낸다 ─────────────
    # 평평한 Span 은 ref 가 하나다. 그래서 끝점 둘 다 같은 ref 를 싣는다 —
    # 끝점마다 ref 가 다른 범위는 이 모양으로 **담을 수 없고**, from_locators 가 거부한다
    @property
    def start(self) -> Locator | None:
        """범위의 시작점. **위치 없는 범위면 `None`** — 모르는 끝점을 만들지 않는다."""
        if self.page_start is None and not (self.external_ref or "").strip():
            return None
        return Locator(unit=self.unit, index=self.page_start, ref=self.external_ref)

    @property
    def end(self) -> Locator | None:
        """범위의 끝점. `page_end` 가 비면 시작점과 같은 순번으로 본다 (단일 단위 범위)."""
        idx = self.page_end if self.page_end is not None else self.page_start
        if idx is None and not (self.external_ref or "").strip():
            return None
        return Locator(unit=self.unit, index=idx, ref=self.external_ref)

    @classmethod
    def from_locators(cls, start: Locator, end: Locator | None = None, *,
                      regions: list[Region] | None = None) -> Span:
        """끝점 두 개로 범위를 만든다. **새 코드가 Span 을 만드는 정문이다.**

        `end` 가 없으면 한 단위짜리 범위(`start`~`start`). 청크는 한 쪽 안에 있어도 범위다.
        """
        end = end or start
        # 🔴 **범위는 한 unit 안에서만.** `page 3 → dom #foo` 는 범위가 아니다 —
        # 비교도 병합도 뜻이 없다 (위 `unit` 주석의 기존 규칙을 생성 시점에 집행한다)
        if start.unit != end.unit:
            raise ValueError(f"Span: 끝점 unit 이 다르다 — {start.unit!r} → {end.unit!r}")
        # 평평한 Span 에는 ref 자리가 하나다. 다르면 한쪽을 조용히 버리게 된다 — 버리지 않고 선다
        if start.ref and end.ref and start.ref != end.ref:
            raise ValueError(
                f"Span: 끝점 ref 가 다르다({start.ref!r} → {end.ref!r}) — 평평한 Span 으로 못 담는다"
            )
        return cls(unit=start.unit, page_start=start.index, page_end=end.index,
                   external_ref=start.ref or end.ref, regions=list(regions or []))


class TokenMeasure(StrictModel):
    """토큰 수 **하나와 그것을 잰 방법**. `token_count: int` 를 대체한다 (D-022 ②).

    벌거벗은 정수를 두면 **누가 센 것인지 사라진다.** 지금 한 코드베이스에
    추정 2.2(옛 청크) · 추정 1.79(새 청크) · 실측(게이트)이 공존한다 —
    `768` 만 보고는 2,048 한도와 비교 가능한지조차 알 수 없다.

    🔴 **실제 임베딩 토큰 수는 여기 안 들어간다.** 그건 모델에 종속돼서
    `bge-m3 → E5` 로 모델만 바꿔도 청크가 변한다 → 재청킹 연쇄.
    그 값은 `EmbeddingResult` 가 갖는다.
    """

    value: int = Field(ge=1)
    method: Literal["estimated", "exact"]
    estimator: str | None = None        # "chars_per_token"
    chars_per_token: float | None = Field(default=None, gt=0)
    tokenizer_id: str | None = None     # exact 일 때 무엇으로 셌나

    @model_validator(mode="after")
    def _method_matches_fields(self) -> TokenMeasure:
        # 방법과 근거가 어긋나면 "쟀다" 는 기록이 거짓이 된다
        if self.method == "exact" and not self.tokenizer_id:
            raise ValueError("method=exact 인데 tokenizer_id 가 없다")
        if self.method == "estimated" and not self.estimator:
            raise ValueError("method=estimated 인데 estimator 가 없다")
        return self


class RefinementRef(StrictModel):
    """정제 한 번의 기록. `metadata` 에서 승격했다 (D-022 ⑤).

    **재현성에 필요한 정보가 자유 dict 에 묻혀 있으면 안 된다.**
    """

    refiner_id: str
    version: str
    config_hash: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)   # merged_chunk_id 등 부품별 정보


def config_hash(cfg: dict[str, Any]) -> str:
    """**resolved canonical config** 의 해시 (D-022 ③).

    raw YAML 이 아니라 해결된 값을 정렬해서 센다 — 같은 뜻의 다른 표기가
    다른 해시를 내면 캐시가 무의미해진다.
    """
    canon = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def content_hash(text: str) -> str:
    """내용 해시. `chunk_id` 는 *정체*, 이건 *내용이 같은가* — 다른 질문이다."""
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


class Lineage(StrictModel):
    """document → page → element → chunk 전 경로.

    이게 있어야 "이 답의 근거가 어느 파서, 어느 정규화 규칙을 거쳐 왔나" 를 역추적할 수 있다.
    실패 원인을 층으로 가르는(파싱 문제냐 검색 문제냐) 유일한 수단이다.
    """

    raw_document_id: str
    parsed_ids: list[str] = Field(min_length=1)        # 여러 파서가 기여할 수 있다
    element_ids: list[str] = Field(min_length=1)       # 청크는 element 여러 개를 묶는다
    normalization_rules_applied: list[str] = Field(default_factory=list)
    # 빈 리스트 = "정규화를 돌렸고 바뀐 게 없다". 규칙을 안 돌린 경우와는
    # NormalizedElement.normalizations 에서 구분된다


class Chunk(FacetedModel):
    """층 4 — 임베딩·색인에 들어가는 단위."""

    chunk_id: str
    document_id: str

    document_order: int = Field(default=0, ge=0)
    # 🔴 **문서 안 순서를 계약으로 만든다** (D-022 ①). 파이썬 리스트 순서에만 있으면
    # JSONL 왕복에서 사라지고, `adjacent_merge` 가 엉뚱한 청크에 파편을 붙인다 — 조용히.
    # 병합은 `min()`, overlap 은 보존. 전략은 노드 안 지역 순번만 넣고
    # 파이프라인이 `assign_document_order()` 로 확정한다

    content: str = Field(min_length=1)    # 검색용 본문. 제목을 앞에 붙인 형태일 수 있다
    content_raw: str | None = None        # 순수 본문. content 와 다를 때만 채운다
    # 둘을 가르는 이유 — 제목 보강(Title Enrichment)이 검색에 도움이 되는지는
    # 재봐야 아는 실험 변수다. 보강본만 남기면 원본으로 되돌려 비교할 수 없다

    element_type: ElementType
    lane: Lane
    chunker_id: str                       # flow | block | record | recursive | whole
    chunker_version: str = "1"            # **로직을 고치면 올린다** — 안 올리면 옛 캐시에 히트한다
    chunker_config: dict[str, Any] = Field(default_factory=dict)
    chunker_config_hash: str | None = None
    # resolved canonical config 의 해시 (D-022 ③). config 전체도 **유지한다** —
    # 청크 파일만으로 해석되는 자족성이 지금 규모에서 더 값지다.
    # 되돌릴 조건: 청크 10만 초과 또는 config 가 청크 크기의 유의미한 비중
    run_id: str | None = None
    # ▲ **provenance 용이고 캐시 identity 가 아니다** — 캐시 키에 넣으면
    # 같은 설정 재실행에서 전부 미스난다
    # 레인별 설정이 그대로 들어온다. prose 는 {target_tokens, overlap_tokens},
    # table 은 {unit: row, repeat_header} — 축이 다르다. 그래서 dict 다

    span: Span
    section_path: list[str] = Field(default_factory=list)

    # ── 구조 출처 — 어느 경로로 붙은 섹션인가 (D-022 ④ · O-13 ①) ──────────
    structure_node_id: str | None = None    # metadata 에서 승격
    structure_sources: list[str] = Field(default_factory=list)
    # 목록인 이유 — **fusion 이 온다**: outline 으로 제목 확인 + heading_pattern 으로 레벨 복원.
    # `StructureNode` 가 source·confidence 를 이미 가지므로 거기까지 복제하지 않는다

    # ── 필터는 청크 층에서 걸린다 — 라우팅 키 둘 다 내려온다 ────────────
    doc_type: str = "unknown"
    edition: str | None = None
    valid_from: date | None = None
    valid_until: date | None = None

    token_measure: TokenMeasure           # **누가 센 토큰인가** (D-022 ②)
    char_count: int = Field(ge=1)
    content_raw_hash: str | None = None   # 내용 동일성 — 임베딩 캐시·dedup·회귀 비교

    # ── 축 ⑦ 검색 위상 — **검색하는 단위와 반환하는 단위의 관계** (D-019) ─────
    # chunk 크기 문제가 아니라 별도 결정이다. 이 셋이 없으면
    # parent-child · sentence-window · auto-merging 을 **잴 수조차 없다.**
    # 색인한 뒤에 넣으면 전량 재색인이라 지금 열어둔다 (bbox 를 처음에 박은 것과 같은 논리).
    parent_chunk_id: str | None = None
    # 실제로 저장된 부모 청크. small-to-big · auto-merging 이 쓴다.
    # **`StructureNode` 로 대신하지 않는 이유** — 그건 원문 구조이고 이건 검색 구조다.
    # 섞으면 "문서가 그렇게 생겼다" 와 "그렇게 검색하기로 했다" 가 구분되지 않는다

    level: int = Field(default=0, ge=0)     # 0 = 잎(검색 단위). 계층 색인에서 쓴다

    context_span: Span | None = None
    # 반환할 때 넓힐 범위. sentence-window 가 쓴다.
    # `parent_chunk_id` 와 다른 것 — 저쪽은 **저장된 부모**, 이쪽은 **반환 시 계산**이다.
    # 둘을 합치면 저장 비용이 다른 두 기법이 한 필드에 섞인다

    refinement_history: list[RefinementRef] = Field(default_factory=list)

    lineage: Lineage
    metadata: dict[str, Any] = Field(default_factory=dict)
    # ▲ **여기 넣지 않는 것**: QA 결과 · 색인 적격성 · 보강 결과 · 실제 임베딩 토큰 수.
    # 전부 sidecar 다 (D-022). 청크는 비싸고 드물게 바뀌고, 저것들은 싸고 자주 바뀐다

    @property
    def token_count(self) -> int:
        """옛 이름. **방법을 잃으므로 새 코드는 `token_measure` 를 쓴다.**"""
        return self.token_measure.value

    @model_validator(mode="after")
    def _char_count_matches(self) -> Chunk:
        # 손으로 채운 값이 본문과 어긋나면 청크 길이 통계가 전부 거짓이 된다
        actual = len(self.content)
        if self.char_count != actual:
            raise ValueError(f"{self.chunk_id}: char_count={self.char_count} 인데 실제 {actual}")
        return self

    @model_validator(mode="after")
    def _topology_is_sane(self) -> Chunk:
        # 자기 자신이 부모면 무한 루프다. 부모 존재 여부는 **청크 집합 단위**라 여기서 못 본다
        if self.parent_chunk_id == self.chunk_id:
            raise ValueError(f"{self.chunk_id}: 자기 자신을 부모로 가리킨다")
        if self.parent_chunk_id and self.level == 0:
            raise ValueError(f"{self.chunk_id}: 부모가 있는데 level 0 이다 — 잎이 아니다")
        return self

    @model_validator(mode="after")
    def _lineage_document_matches(self) -> Chunk:
        if self.lineage.raw_document_id != self.document_id:
            raise ValueError(
                f"{self.chunk_id}: document_id 와 lineage.raw_document_id 가 다르다"
            )
        return self
