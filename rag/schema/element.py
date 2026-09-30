"""층 3 — `NormalizedElement`. 여러 파서 출력이 **하나의 공통 형태로 합쳐지는 자리**.

이 프로젝트의 심장이 여기다. 두 가지가 여기서만 해결된다:

1. **파서 융합** — 본문은 pypdf, 표는 DeepDOC (G-02). `Provenance.sources[]` 가
   한 element 가 어느 파서들에서 왔는지를 담는다.
2. **정규화** — DeepDOC 이 한글 띄어쓰기를 전부 잃고(G-01, 원인은
   `pdf_parser.py:817` 허용 목록에 `가-힣` 누락) BM25 가 죽었다(G-07: 0.243 vs 0.500).
   원본 자체에도 결함이 있다 — 표지·목차에 자간 삽입과 글자 반복이 동시에 걸려 있다(C-03).
   **어느 프레임워크에도 이 단계가 없다** (PLAN §4⑤). 그래서 자체 모듈을 짓는다.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import FacetedModel, StrictModel
from rag.schema.locator import Locator


class ElementType(str, Enum):
    """공통 요소 유형. 파서 원어(`ParsedBlock.block_type`)를 이것으로 번역한다."""

    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    LIST = "list"
    FIGURE = "figure"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    HEADER = "header"          # 머리말 — 검색에 무의미하다. 제거 대상 (G-03)
    FOOTER = "footer"


class Lane(str, Enum):
    """레인 — 어느 처리 경로를 탔나.

    청킹 단위가 레인마다 다르기 때문에 필요하다. 산문만 `target_tokens` 가 있고
    표는 1행이 1청크, 슬라이드는 1장이 1청크다 (PLAN §4②).
    전역 `chunk_size` 하나로는 이걸 표현할 방법이 없다.
    """

    PROSE = "prose"
    TABLE = "table"
    FIGURE = "figure"          # VLM 경로. 지금은 안 쓴다
    SLIDE = "slide"            # 두 번째 코퍼스가 붙을 때 (PLAN §8)


class SourceRole(str, Enum):
    """이 파서가 무엇을 기여했나.

    같은 element 를 두 파서가 만들 수 있다 — 예: 표의 **좌표**는 DeepDOC 에서,
    **셀 텍스트**는 나중에 MinerU 에서. 그때 어느 쪽이 무엇을 줬는지 구분해야 한다.
    """

    TEXT = "text"              # 텍스트 본문을 이 파서가 줬다
    LAYOUT = "layout"          # 좌표·구조를 이 파서가 줬다
    TABLE = "table"            # 표 HTML 을 이 파서가 줬다
    OCR = "ocr"
    VLM = "vlm"


#: 좌표 frame 이름 — **확인된 frame 만** (P-064 · 3f). `Region.coordinate_space` 의 어휘라 스키마에 둔다.
#: 어느 파싱본이 어느 frame 인지 **복원**하는 것은 어댑터 몫(`rag/parsers/dbx_json.coordinate_space_for`)
IMAGE_NATIVE = "databricks.ai_parse.image_native"   # 이미지 입력 — 원본 픽셀 1:1 (R4 JPG 960×540 로 확인)
PDF_RENDER = "databricks.ai_parse.pdf_render"       # PDF 입력 — 벤더가 렌더한 frame. 배율 미확인


class Region(StrictModel):
    """물리 좌표 하나 — **어느 surface 위의, 어느 좌표계의** 사각형인가 (P-064 ④ · P0-3 3f).

    전에는 `BBox(page_no, x0, x1, top, bottom)` 였다. `page_no` 는 좌표의 속성이 아니라 **좌표를 해석할
    surface 를 고르는 값**이었다(실측 2026-09-28 — R4 는 슬라이드별 JPG 위 좌표, econ 은 벤더가 렌더한
    PDF 쪽 위 좌표). 그래서 surface 는 `locator` 로, 좌표 frame 은 `coordinate_space` 로 가른다.

    - `locator` — 좌표를 해석할 surface. 논리 위치(`Locator`)와 같은 타입이다
    - `coordinate_space` — **확인된** 좌표 frame 만 선언한다. 모르면 `None`.
      `databricks.ai_parse.image_native`(이미지 입력 — 원본 픽셀 1:1, 실측) ·
      `databricks.ai_parse.pdf_render`(PDF 입력 — 벤더 렌더 frame. **DPI·배율은 주장하지 않는다**)
    - 좌표 — 원점 좌상단 · y 아래로 증가(두 frame 모두 실측). 필드는 옛 `BBox` 그대로 둔다

    🔴 **`None` 은 "같은 좌표계" 가 아니다.** 비교는 `comparable_with()` 한 곳 — 같은 surface 이고 **알려진**
    같은 좌표계일 때만. 좌표 변환·여러 영역은 없다(P0-5).
    좌표가 없는 element(pypdf·HTML)는 Region 이 None 이다 — 그것도 사실이다.
    """

    locator: Locator
    coordinate_space: str | None = None
    x0: float
    x1: float
    top: float
    bottom: float

    @model_validator(mode="after")
    def _ordered(self) -> Region:
        # 좌표가 뒤집혀 있으면 하이라이트가 엉뚱한 자리를 가리킨다. 조용히 넘기지 않는다
        # (top ≤ bottom 은 y 가 아래로 증가하는 frame 이라는 전제다 — 두 frame 모두 실측)
        if self.x0 > self.x1:
            raise ValueError(f"{self.locator}: x0({self.x0}) > x1({self.x1})")
        if self.top > self.bottom:
            raise ValueError(f"{self.locator}: top({self.top}) > bottom({self.bottom})")
        return self

    def comparable_with(self, other: Region) -> bool:
        """두 좌표를 **비교해도 되나** — 같은 surface · 같은 **알려진** 좌표계.

        `None == None` 으로 통과시키지 않는다 — 둘 다 모르는 것은 같다는 증거가 아니다.
        같은 producer 도 입력(이미지·PDF)에 따라 다른 frame 을 낸다(실측) — 이름이 같아야 같다.
        """
        return (self.coordinate_space is not None
                and self.coordinate_space == other.coordinate_space
                and (self.locator.unit, self.locator.index, self.locator.ref)
                == (other.locator.unit, other.locator.index, other.locator.ref))


class ProvenanceSource(StrictModel):
    """이 element 에 기여한 파서 하나."""

    parsed_id: str
    parser_id: str
    role: SourceRole


class Provenance(StrictModel):
    """이 element 가 어디서 왔나. **단일 객체가 아니라 목록이다.**

    element 하나가 여러 파서 결과를 합쳐 만들어질 수 있다. 단일 `parser_id` 로 짜면
    표의 좌표와 셀 텍스트를 다른 파서에서 가져오는 구성을 표현할 수 없다.
    """

    sources: list[ProvenanceSource] = Field(min_length=1)
    lane: Lane
    selection_rule: str | None = None
    # 어느 정책이 이 파서를 골랐나. 예: "element_type=table → deepdoc 우선".
    # 실험에서 선택 정책을 바꿀 때, 결과 차이가 정책 때문인지 추적할 수 있어야 한다.

    @model_validator(mode="after")
    def _no_duplicate_roles(self) -> Provenance:
        # 같은 role 을 두 파서가 주면 어느 것이 채택됐는지 모른다
        roles = [s.role for s in self.sources]
        dup = {r for r in roles if roles.count(r) > 1}
        if dup:
            raise ValueError(f"role 중복 {sorted(r.value for r in dup)} — 무엇이 채택됐는지 불명")
        return self


class Normalization(StrictModel):
    """정규화 규칙 하나의 적용 기록.

    `applied=False` 를 **남기는 것이 요점이다.** "규칙을 돌렸고 해당 없었다" 와
    "규칙을 안 돌렸다" 는 완전히 다른 사실이고, 실험 결과를 해석할 때 그 차이가 결론을 가른다.
    """

    rule: str                             # dedup_repeated_glyphs | strip_intra_char_space | ...
    applied: bool
    changed_chars: int = Field(default=0, ge=0)
    note: str | None = None

    @model_validator(mode="after")
    def _applied_means_changed(self) -> Normalization:
        # 적용했다면서 한 글자도 안 바뀐 건 규칙이 죽어 있다는 신호다
        if self.applied and self.changed_chars == 0:
            raise ValueError(f"{self.rule}: applied=True 인데 changed_chars=0 — 규칙이 도는가")
        return self


class NormalizedElement(FacetedModel):
    """층 3 — 공통 형태의 문서 조각. 이 뒤 모든 모듈은 이 모양만 안다."""

    element_id: str                       # "<document_id>::p<page>::e<seq>" (unit 이 page 가 아니면 그 단위)
    document_id: str

    # ── 위치 — **쪽이 유일한 단위가 아니다** ─────────────────────────────
    unit: str = "page"                    # page | slide | sheet | turn | node | ...
    # 자유 문자열이다. Literal 로 닫으면 새 포맷마다 코어 스키마를 고쳐야 하고,
    # 그건 범용 kit 이라는 목적과 정면으로 어긋난다. 포맷 검증은 corpus policy 의 일이다
    page_no: int | None = Field(default=None, ge=1)
    # unit 단위의 **정수 순번**. 슬라이드·시트도 여기 온다 (unit 이 뜻을 준다).
    # None = 정수 순서가 없는 포맷(HTML DOM · 대화). 그때는 ref 가 위치를 갖는다
    ref: str | None = None                # 코퍼스별 자유 형식. 예: "turn:184-191", "css:#main>p:3"

    order_in_page: int = Field(ge=0)      # 읽는 순서. 같은 page_no 안에서 유일

    element_type: ElementType
    text: str | None = None               # 표를 뺀 모든 유형에서 필수
    table_html: str | None = None         # element_type=table 일 때만

    region: Region | None = None          # 물리 좌표 (3f — 옛 `bbox`). 좌표를 못 주는 파서에서 왔으면 None
    section_path: list[str] = Field(default_factory=list)
    # 예: ["Ⅰ. 개요 및 전망", "2. 부문별 전망", "주요 지표"]
    # PDF 북마크(C-02)에서 왔다. 비어 있으면 "섹션을 못 붙였다" 는 뜻이고 그것도 기록이다

    provenance: Provenance

    # ── 정규화 이력 — 실험 레버의 흔적 ──────────────────────────────────
    normalizations: list[Normalization] = Field(default_factory=list)
    text_before_normalization: str | None = None
    # 원문을 보관한다. 규칙이 문장을 망가뜨렸을 때 되돌릴 수 있어야 하고,
    # 규칙을 켜고 끈 차이를 나중에 재계산할 수 있어야 한다

    # ── 라우팅 키는 여기까지 내려온다 ───────────────────────────────────
    # 시점(edition) 과 문서종류(doc_type) 둘 다. 라우팅 키가 두 개라서(PLAN §4⑥)
    # 하나만 내리면 검색층에서 레인을 못 가른다
    doc_type: str = "unknown"
    edition: str | None = None
    valid_from: date | None = None
    valid_until: date | None = None

    # ── 파서가 주는 품질·설명 신호 — 파서마다 있고 없다 ──────────────────
    confidence: float | None = None
    # 파서가 이 요소를 얼마나 확신하는가. **None = 그 파서가 안 준다** (pypdf·DeepDOC).
    # 1급으로 올린 이유: metadata 에 묻으면 QA 관문에서도 검색 필터에서도 못 쓴다.
    # Databricks ai_parse_document 는 0.5724~1.0 을 준다 (figure-readout.md F-01).
    # ▲ 이 값이 오독을 예고하는지는 아직 안 쟀다 — 표본 1건뿐

    description: str | None = None
    # **원문이 아니라 파서가 생성한 설명문이다.** 지금은 figure 의 VLM 캡션이 여기 온다.
    # text 에 합치지 않는 이유가 요점이다 — 합치면 생성문이 원문인 척하고,
    # 그 청크가 검색되면 "문서에 이렇게 쓰여 있다" 고 인용하게 된다.
    # 실측: 박스플롯을 "Two line graphs" 라고 했다 (F-04). **색인에서 제외한다**
    description_source: str | None = None   # 누가 만들었나. "parser" | "vlm/<model>" | None

    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def locator(self) -> Locator | None:
        """위치의 정본 뷰 (P-064 · 3b). 필드(`unit`·`page_no`·`ref`)가 곧 Locator 의 세 칸이다.

        `None` = 위치를 모른다 — 정상 상태다(P-064 ⑥). `unit` 은 남지만 위치가 없으면 뜻이 없다.
        """
        if self.page_no is None and not (self.ref or "").strip():
            return None
        return Locator(unit=self.unit, index=self.page_no, ref=self.ref)

    # 🔴 **`_has_location`(위치 없으면 거부)은 폐기했다** (P-064 ⑥ · 3d). 출처 귀속은 `document_id` +
    # `provenance.sources`(min_length=1)가 이미 강제한다. 로컬 위치는 **선택**이다 — 위치를 못 주는
    # 입력(OCR·API·VLM·쪽 모르는 벤더 element)의 **내용을 버리면** 인용 정밀도 문제가 검색 정보
    # 손실로 바뀐다. 둘은 다른 실패다. 대신 얼마나 모르는지는 잰다(`normalize.locator_coverage`)

    @model_validator(mode="after")
    def _confidence_range(self) -> NormalizedElement:
        # 파서마다 척도가 다를 수 있다. 0~1 로 정규화해 담는 것을 계약으로 강제한다
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"{self.element_id}: confidence={self.confidence} — 0~1 로 정규화해 담는다")
        return self

    @model_validator(mode="after")
    def _description_needs_source(self) -> NormalizedElement:
        # 생성문의 출처를 안 적으면 나중에 원문과 구분할 수 없다
        if self.description and not self.description_source:
            raise ValueError(f"{self.element_id}: description 이 있으면 description_source 를 밝힌다")
        return self

    @model_validator(mode="after")
    def _content_present(self) -> NormalizedElement:
        # 표는 HTML, 나머지는 텍스트. 둘 다 비면 빈 element 가 인덱스에 들어간다 (G-03)
        if self.element_type is ElementType.TABLE:
            if not self.table_html:
                raise ValueError(f"{self.element_id}: table 인데 table_html 이 비었다")
        elif self.element_type is ElementType.FIGURE:
            pass                          # 그림은 캡션만 있거나 아무것도 없을 수 있다
        elif not self.text:
            raise ValueError(f"{self.element_id}: {self.element_type.value} 인데 text 가 비었다")
        return self

    @model_validator(mode="after")
    def _region_on_own_page(self) -> NormalizedElement:
        # 좌표의 surface 와 element 의 쪽이 다르면 하이라이트가 엉뚱한 쪽을 연다
        if self.region and self.region.locator.index != self.page_no:
            raise ValueError(
                f"{self.element_id}: page_no={self.page_no} 인데 region surface={self.region.locator.index}"
            )
        return self

    @model_validator(mode="after")
    def _before_text_required_when_changed(self) -> NormalizedElement:
        # 뭔가 바꿨다면 원문이 있어야 되돌릴 수 있다
        changed = any(n.applied for n in self.normalizations)
        if changed and self.text_before_normalization is None:
            raise ValueError(f"{self.element_id}: 정규화를 적용했는데 원문이 없다 — 되돌릴 수 없다")
        return self
