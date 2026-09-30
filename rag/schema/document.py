"""층 1~2 — 파일 그 자체(`RawDocument`) 와 파서 한 번의 원시 출력(`ParsedArtifact`).

`RawDocument : ParsedArtifact = 1:N` 이다. 한 문서를 파서 여럿이 동시에 읽는다 —
이 코퍼스에서 본문은 pypdf, 표는 DeepDOC 이 맞다(G-02: 표 보존과 한글 띄어쓰기가
양자택일이다). 파서를 "고르는" 구조로 짜면 이 코퍼스를 처리할 수 없다.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """모든 계약 모델의 바탕.

    `extra="forbid"` 가 핵심이다. 오타 난 필드를 조용히 무시하면 "설정을 바꿨는데
    결과가 안 변한다" 는 가장 비싼 디버깅이 생긴다. 계약 위반은 즉시 터뜨린다.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class FacetedModel(StrictModel):
    """축(facet) 값을 갖는 계약. 🔴 **축은 하나가 아니고 이름도 `edition` 이 아니다.**

    앞 코퍼스는 축이 **시점(판본)** 하나였고 그래서 `edition` 이 1급 필드로 박혔다 —
    스키마 6곳, 코드 전체 **47건 / 29파일** `[실측 2026-09-17]`.
    축이 제품·국가·개정이면 그 이름이 **거짓**이 된다. 실제로 장난감 코퍼스에서
    축을 `model` 로 잡았는데 `edition` 에 담겼다.

    ⇒ **축 값은 `facets` 에 둔다.** `{"edition": "2026-08"}` · `{"model": "m1"}` ·
    `{"product": "A", "country": "KR"}` — **둘 이상도 된다.**

    ▲ **`edition` 필드는 남긴다.** `facets["edition"]` 과 **양방향으로 동기화**되므로
    기존 47곳이 안 깨진다. 점진 이행이고, 다 옮긴 뒤에 필드를 뺀다.
    """

    facets: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _sync_edition_facet(cls, data: Any) -> Any:
        # 🔴 `mode="after"` 에서 대입하면 `validate_assignment=True` 때문에 재귀한다.
        # 입력 단계에서 맞춘다 — 어느 쪽으로 들어와도 둘이 같아진다
        if not isinstance(data, dict):
            return data
        facets = dict(data.get("facets") or {})
        ed = data.get("edition")
        if ed:
            facets["edition"] = ed
        elif facets.get("edition"):
            data = {**data, "edition": facets["edition"]}
        return {**data, "facets": facets} if facets or "facets" in data else data


class EditionSource(str, Enum):
    """판본(시점)을 어디서 뽑았나.

    이 필드가 필요한 이유 — 파일명이 판본마다 일관되지 않고(C-05: 하나는 `%20` URL
    인코딩, 하나는 `(부제)` 누락), 2026-05 판은 1쪽 텍스트가 거의 비어서
    본문에서 판본을 못 뽑는다(C-04). 출처를 안 남기면 틀린 판본이 박혀도 추적이 안 된다.
    """

    FILENAME = "filename"      # 파일명 파싱 — 가장 흔하지만 표기 변형에 약하다
    PDF_META = "pdf_meta"      # PDF 문서 속성
    BODY = "body"              # 본문 텍스트에서 추출 — C-04 때문에 신뢰도 최하
    MANUAL = "manual"          # 사람이 지정. 위 셋이 전부 실패했을 때
    UNKNOWN = "unknown"        # 못 뽑았다. 빈 문자열로 두지 않는다


class ParserStatus(str, Enum):
    """파싱 결과 상태.

    `ok` / `failed` 를 구분하는 것이 이 계약에서 가장 중요한 한 가지다.
    파서가 조용히 빈 문자열을 뱉으면 "문서에 내용이 없다" 와 "파서가 죽었다" 를
    구분할 수 없고, 그 구분이 안 되면 검색이 안 되는 원인을 영원히 못 찾는다.
    """

    OK = "ok"
    PARTIAL = "partial"        # 일부 페이지 실패. `failed_pages` 가 비어 있으면 안 된다
    FAILED = "failed"          # 전부 실패. `error` 가 비어 있으면 안 된다


class RawDocument(FacetedModel):
    """층 1 — 파일 하나. 아직 아무것도 읽지 않은 상태."""

    document_id: str                      # 사람이 읽는 안정 식별자. 예: "econ-2026-02"
    source_path: str                      # `source/` 기준 경로
    source_filename_raw: str              # 원본 파일명 그대로. `%20` 도 고치지 않는다 (PLAN §9)
    content_hash: str                     # "sha256:..." — 재색인 방지 + 실험 재현의 닻
    mime_type: str
    page_count: int | None = None         # PDF 가 아니면 None. 0 과 다르다

    # ── 시점(판본)은 1급 필드다 ────────────────────────────────────────────
    # metadata 에 묻으면 필터를 걸겠다는 선언이 없어진다. 이 코퍼스는 5판본이 같은
    # 질문에 각각 답을 갖고(C-01), 시점 없이 물었을 때 실제로 오답이 났다
    # (G-15: 2.8% 로 답, 정답 3.3%). 시점은 부가정보가 아니라 정답을 가르는 축이다.
    edition: str | None = None            # "2026-02" 같은 판본 라벨
    valid_from: date | None = None         # 이 문서가 "언제 시점의 주장" 인가
    valid_until: date | None = None        # 다음 판본이 나오면 닫힌다
    edition_source: EditionSource = EditionSource.UNKNOWN

    # ── 라우팅 키는 (확장자, 문서종류) 두 개다 (PLAN §4⑥) ─────────────────
    doc_type: str = "unknown"             # report | contract | paper | slide | qa | ...
    publisher: str | None = None
    ingested_at: datetime | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)
    # metadata = "필터를 걸겠다고 선언하지 않은 확장 칸".
    # routing·filtering·시점 해석에 쓰는 필드는 위로 승격한다. 그게 규칙이다.

    @model_validator(mode="after")
    def _check_validity_window(self) -> RawDocument:
        # 유효기간이 뒤집혀 있으면 시점 필터가 조용히 아무것도 안 맞춘다
        if self.valid_from and self.valid_until and self.valid_from > self.valid_until:
            raise ValueError(f"valid_from({self.valid_from}) > valid_until({self.valid_until})")
        return self

    @model_validator(mode="after")
    def _check_edition_source(self) -> RawDocument:
        # 판본은 있는데 출처가 unknown 이면 나중에 검증할 수가 없다
        if self.edition and self.edition_source is EditionSource.UNKNOWN:
            raise ValueError("edition 이 있으면 edition_source 를 밝힌다 (C-04·C-05)")
        return self


# ── 위치 (P-064) ─────────────────────────────────────────────────────────────
# 정의는 여기, 공개 경로는 `rag.schema.locator` 다. locator.py 에 두면 이 모듈과
# 서로 import 하는 순환이 생긴다(StrictModel 은 여기 있고 RawUnit 은 Locator 가 필요하다)
class Locator(StrictModel):
    """원문 안의 **논리적 위치 하나** (점). 물리 좌표는 여기 없다 — `Region`(`schema/element.py`) 몫.

    - `unit`  — 위치 단위. `page`·`slide`·`sheet`·`section`·`dom`·`turn` …
      **enum 으로 닫지 않는다.** 새 포맷마다 코어 스키마를 고치게 되고, 그건 범용 kit 목적과
      정면으로 어긋난다(`element.py` 의 기존 판단). 알려진 값 검사는 corpus policy 의 일이다
    - `index` — unit 안의 **1-based 정수 순번**. 정수 순서가 없는 포맷(DOM·section)은 `None`
    - `ref`   — 코퍼스별 **불투명** 참조. `"f1"` · `"#main/article/p[4]"` · `"turn:184"`.
      ID 에 넣을 때는 구분자 안전한 직렬화를 거친다(3c 에서 정한다) — 여기선 해석하지 않는다

    🔴 **`index` 와 `ref` 는 독립이다 — 둘 다 있으면 둘 다 보존한다.**
    `page 13 + figure f1` 에서 ref 가 있다고 쪽을 버리면 provenance 가 약해진다.
    `build.py` docstring 의 "ref 가 있으면 page_no 는 비운다" 는 **폐기한 옛 계약**이다(P-064 ⑤).
    """

    # 기본값을 두지 않는다 — 새 코드는 단위를 **항상 밝힌다**. "page" 기본값이 있으면
    # HTML 을 만들던 코드가 단위를 빠뜨려도 조용히 page 가 된다. 그게 이번에 고치는 버그다
    unit: str = Field(min_length=1)
    index: int | None = Field(default=None, ge=1)   # 0-based 출처는 어댑터가 고친다
    ref: str | None = None

    @model_validator(mode="after")
    def _points_somewhere(self) -> Locator:
        # 둘 다 비면 "단위만 있고 어디인지 없는" 위치다 — 그건 위치가 아니라 None 이어야 한다
        if self.index is None and not (self.ref or "").strip():
            raise ValueError(
                f"Locator(unit={self.unit!r}): index · ref 중 최소 하나가 필요하다 — "
                "위치를 모르면 Locator 를 만들지 말고 None 으로 둔다"
            )
        # 공백 단위는 min_length 를 빠져나간다. " " 는 단위가 아니다
        if not self.unit.strip():
            raise ValueError("Locator: unit 이 공백이다")
        return self


class ParsedBlock(StrictModel):
    """파서가 좌표와 함께 준 덩어리. 레이아웃 파서만 채운다.

    pypdf 처럼 좌표를 안 주는 파서는 `RawPage.blocks = None` 이다.
    빈 리스트(`[]`)와 다르다 — `[]` 는 "확인했고 없다", `None` 은 "이 파서는 못 준다".
    """

    block_type: str                       # "table" | "figure" | "text" — 파서 원어 그대로 둔다
    bbox: list[float] | None = None        # [x0, top, x1, bottom] — 파서 원본 표현. 정규화 층이 `Region` 으로 옮긴다
    text: str | None = None
    html: str | None = None                # 표는 DeepDOC 이 HTML 로 준다 (G-02)
    extra: dict[str, Any] = Field(default_factory=dict)


class RawPage(StrictModel):
    """파서가 본 페이지 하나. **여기서 통일하지 않는다** — 원시 출력 그대로 담는다."""

    page_no: int = Field(ge=1)             # 1-based. PDF 쪽번호와 맞춘다
    text: str | None = None                # None = 이 파서가 텍스트를 못 냈다
    blocks: list[ParsedBlock] | None = None

    @model_validator(mode="after")
    def _not_both_empty(self) -> RawPage:
        # 텍스트도 블록도 없는 페이지는 파싱 실패의 신호다. 조용히 통과시키지 않는다
        if self.text is None and self.blocks is None:
            raise ValueError(f"p{self.page_no}: text 와 blocks 가 모두 없다 — 실패로 기록한다")
        return self


class RawUnit(StrictModel):
    """층 2 정본 — **파서가 처리한 원문 그릇 하나** (P-064 · P0-3 3c).

    `RawPage` 는 "쪽" 을 전제한다. 쪽이 없는 포맷(HTML·MD)은 그 전제 때문에 `page_no=1` 을
    지어냈고, 그 가짜 1 이 인용의 `p.1` 까지 내려갔다(log v14). 그릇의 크기는 포맷마다 다르다 —
    PDF 는 쪽 하나, HTML·MD 는 **문서 하나**다. 🔴 **하류는 `RawUnit == page` 라고 가정하지 않는다.**

    - `locator` — 이 그릇이 원문 어디인가. `None` = **모른다**(Databricks 가 쪽을 안 준 element).
      HTML·MD 는 `Locator(unit="document", ref=document_id)` — "이 문서 전체" 라는 **아는** 위치다.
      둘은 다르다: 문서 전체를 None 으로 쓰면 "모른다" 와 섞인다
    - `element_unit` — 이 그릇 안 블록들의 `extra["ref"]` 가 **무슨 단위의 위치인가.**
      파서가 실제로 관측한 단위만 적는다 — HTML `dom` · MD `block`. MD 를 `section` 이라 부르면
      파서가 만들지도 않은 구조를 파서 출처인 척하게 된다(구조는 층 3 의 일)

    🔴 **그릇의 위치로 element 의 위치를 덮어쓰지 않는다.** element 는 블록 ref 를 쓰고, 그릇의
    `document` locator 를 element 에 복사하지 않는다(`normalize/build.py`).
    """

    locator: Locator | None
    element_unit: str = Field(min_length=1)
    text: str | None = None
    blocks: list[ParsedBlock] | None = None

    @model_validator(mode="after")
    def _not_both_empty(self) -> RawUnit:
        # RawPage 와 같은 규율 — 텍스트도 블록도 없으면 파싱 실패의 신호다
        if self.text is None and self.blocks is None:
            raise ValueError(f"RawUnit({self.locator}): text 와 blocks 가 모두 없다 — 실패로 기록한다")
        return self

    @classmethod
    def from_page(cls, page: RawPage, unit: str) -> RawUnit:
        """`RawPage` 호환 어댑터 — **PDF 경로가 바이트 단위로 안 바뀌는 자리.**

        `unit` 은 코퍼스가 정한 위치 단위(`build_elements(unit=...)`). 쪽 그릇이므로 그 쪽 번호가
        그릇의 index 이고, 그 안 element 도 같은 단위·같은 번호를 쓴다(기존 동작 그대로).
        """
        return cls(locator=Locator(unit=unit, index=page.page_no), element_unit=unit,
                   text=page.text, blocks=page.blocks)


class OutlineEntry(StrictModel):
    """목차 한 줄 — PDF 북마크 · HTML `h1~h6` · MD `#`. 구조 경계의 1순위 재료다.

    5판본 전부에 북마크가 24~39개 있다(C-02). 본문에서 제목을 추정하는 것보다 정확하므로,
    섹션 경계는 이걸 먼저 쓰고 추정은 fallback 으로 둔다.

    ▲ **`page_no + ref` 는 과도기 호환 표현이다** (P-064 · 3c). 위치 의미의 정본은 `Locator` 이고
    이 둘은 결국 `locator: Locator` 로 수렴한다 — 또 하나의 정본으로 취급하지 않는다.
    PDF 는 `page_no=4` · HTML 은 `ref=<DOM 경로>` · MD 는 `ref="block:7"`. 쪽 없는 포맷에
    `page_no=1` 을 넣던 회피는 폐기했다.
    """

    level: int = Field(ge=1)
    title: str
    page_no: int | None = Field(default=None, ge=1)
    ref: str | None = None

    @model_validator(mode="after")
    def _has_location(self) -> OutlineEntry:
        # 목차 줄은 사람이 쓴 경계다 — 어디를 가리키는지 없으면 구조를 세울 수 없다
        if self.page_no is None and not (self.ref or "").strip():
            raise ValueError(f"OutlineEntry({self.title!r}): page_no · ref 중 최소 하나가 필요하다")
        return self


class ParsedArtifact(StrictModel):
    """층 2 — 파서 한 번의 결과.

    이름이 `ParsedDocument` 가 아니라 `ParsedArtifact` 인 이유: 문서 하나가 아니라
    **문서를 한 파서로 읽은 산출물 하나**다. 한 문서에 여러 개가 생긴다.
    """

    parsed_id: str                        # "<document_id>::<parser_id>::v<n>"
    document_id: str

    parser_id: str                        # pypdf | deepdoc | docling | mineru | unstructured | ...
    parser_version: str                   # 버전이 없으면 재현이 안 된다 (D-006 에서 밟은 종류의 함정)
    parser_config: dict[str, Any] = Field(default_factory=dict)

    status: ParserStatus
    # ▲ **옛 필드 이름이다.** 값은 실패한 소스 단위의 순번이고, 쪽 기반 문서에서만 쪽 번호다.
    # 이름을 바꾸면 파싱본 JSON 모양이 바뀌므로 유지한다 (P-064 · P0-3 종료 audit)
    failed_pages: list[int] = Field(default_factory=list)
    fallback_chain: list[str] = Field(default_factory=list)  # 실제로 밟은 경로. 계획이 아니라 실적
    # 🔴 **이 파싱본이 어느 원본에서 왔나** (2026-09-29 · 사용자 실측). 없으면 채택 때 "있나" 만 보게 되고,
    # 원본이 바뀌었거나 stem 만 같은 다른 문서여도 옛 파싱본을 조용히 재사용한다. `parse.py` 가 채운다.
    # 옛 파싱본(R4)은 None — 재파싱 금지(P-008)라 채택은 되되 "대조 불가" 로 말한다
    source_content_hash: str | None = None   # RawDocument.content_hash ("sha256:…")
    source_filename: str | None = None       # 원본 파일명 — stem 충돌을 사람이 볼 수 있게
    error: str | None = None              # failed 면 원문을 그대로. 요약하면 진단이 지워진다

    raw_pages: list[RawPage] = Field(default_factory=list)
    # ▲ 쪽 그릇은 `raw_pages`(PDF 호환 입력), 그 밖의 그릇은 `raw_units`. 하류는 둘을 직접 읽지 말고
    # `units()` 하나로 읽는다 — `RawPage | RawUnit` 을 둘 다 아는 하류를 만들지 않는다(P-064 ①)
    raw_units: list[RawUnit] = Field(default_factory=list)
    outline: list[OutlineEntry] = Field(default_factory=list)

    def units(self, unit: str = "page") -> list[RawUnit]:
        """층 2 의 정본 뷰 — 쪽 그릇을 `RawUnit` 으로 바꿔 **앞에**, 원래 `RawUnit` 을 **뒤에** 둔다.

        순서가 계약이다: element 일련번호(`e<n>`)가 이 순서로 매겨지고 chunk_id 가 된다.
        쪽을 앞에 두는 한 `raw_pages` 만 쓰는 PDF 산출물의 번호는 전과 같다.
        """
        return [RawUnit.from_page(p, unit) for p in self.raw_pages] + list(self.raw_units)

    @model_validator(mode="after")
    def _status_consistency(self) -> ParsedArtifact:
        # 상태와 증거가 어긋나면 그 자리에서 터뜨린다. 사후 감사로 때우지 않는다
        if self.status is ParserStatus.FAILED:
            if not self.error:
                raise ValueError("status=failed 인데 error 가 비었다 — 조용한 실패 금지")
            if self.raw_pages or self.raw_units:
                raise ValueError("status=failed 인데 raw_pages/raw_units 가 있다 — partial 아닌가")
        if self.status is ParserStatus.PARTIAL and not self.failed_pages:
            raise ValueError("status=partial 인데 failed_pages 가 비었다 — 어디가 실패했나")
        if self.status is ParserStatus.OK:
            if self.failed_pages:
                raise ValueError("status=ok 인데 failed_pages 가 있다 — partial 이다")
            if not self.raw_pages and not self.raw_units:
                raise ValueError("status=ok 인데 raw_pages·raw_units 가 비었다 — 빈 출력은 실패다")
        return self
