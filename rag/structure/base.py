"""축 ① — **구조의 정본.** 내용이 어떻게 묶이는가.

세 정본을 가른다 (D-018):

    NormalizedElement   내용 — 무엇이 추출됐나       (rag/schema/element.py)
    StructureNode       뼈대 — 그것들이 어떻게 묶이나  (이 파일)
    Chunk               검색 단위 — 무엇을 넣나       (rag/schema/chunk.py)

**뼈대는 내용을 담지 않고 가리킨다.** `node_type` 에 `paragraph`·`table`·`figure` 가 없는 게
요점이다 — 그건 요소의 유형이지 뼈대의 유형이 아니다. 담으면 정본이 둘이 된다.

포맷마다 구현은 다르되(`pdf/` · 나중에 `ppt/` · `image/`) **이 모양으로 나오면
뒤쪽은 포맷을 몰라도 된다.** 그게 "구현은 포맷 전용이어도 되지만 계약은 아니다" 의 뜻이다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import StrictModel
from rag.schema.locator import Locator


class NodeType(str, Enum):
    """뼈대의 유형 — **담는 것**만. 담기는 것은 `ElementType` 이다."""

    ROOT = "root"        # 문서 하나에 정확히 하나. 구조가 없어도 이것만은 있다
    SECTION = "section"  # PDF 절 · DOCX 제목 계층
    SLIDE = "slide"      # PPTX 한 장
    SHEET = "sheet"      # XLSX 시트
    REGION = "region"    # 이미지 안 영역 (OCR·VLM 이 잡은 것)
    GROUP = "group"      # 위 어디에도 안 맞는 묶음 (도표+캡션+주석 등)


class StructureOrigin(str, Enum):
    """구조를 어디서 얻었나. `Chunk.section_source` 로 내려간다."""

    PDF_OUTLINE = "pdf_outline"          # PDF 북마크
    HEADING_PATTERN = "heading_pattern"  # 본문에서 번호·불릿 추정
    DOC_STYLE = "doc_style"              # DOCX 제목 스타일 · 마크다운 `#`
    PPT_LAYOUT = "ppt_layout"            # 슬라이드 레이아웃
    SHEET_INDEX = "sheet_index"          # 시트 목록
    OCR = "ocr"
    VLM = "vlm"
    MANUAL = "manual"
    NONE = "none"                        # 구조가 없다. **실패가 아니라 결론이다**


# 🔴 **구조 층 전용 `Locator`·`LocatorUnit` 은 폐기했다** (P-064 · P0-3 3e). 위치 정본이 둘이었다 —
# 여기는 닫힌 enum(page·slide·sheet) + `index` 필수, 층 3~4 는 자유 unit + optional. 그래서 HTML·MD
# 목차는 **담을 자리가 없어 위치를 버렸다**(`parsed_outline` 이 None 을 냈다). 이제 통합 `Locator` 하나다.
# ▲ 옛 `bbox` 칸은 **아무도 채우지도 읽지도 않았다**(실측 2026-09-28) — 옮기지 않았다. 좌표는 3f `Region` 몫


class StructureNode(StrictModel):
    """뼈대 노드 하나."""

    node_id: str
    document_id: str
    node_type: NodeType
    title: str | None = None
    parent_id: str | None = None
    level: int = Field(ge=0)
    order: int = Field(ge=0)              # 형제 안에서의 순서
    locator: Locator | None = None        # ROOT 는 없을 수 있다
    source: StructureOrigin
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    element_ids: list[str] = Field(default_factory=list)
    # ★ **직접 소속만 담는다** (D-018). 하위 노드의 요소를 조상에 복제하지 않는다 —
    # 복제하면 요소를 옮기거나 지울 때 여러 곳을 같이 고쳐야 하고 정합성이 깨진다.
    # 하위까지 필요하면 `DocumentStructure.descendant_elements()` 로 계산한다.

    # 구조를 본문에 붙일 때 쓴 근거. 못 붙였으면 None — **버리지 않고 남긴다**
    matched_element_id: str | None = None
    match_score: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _root_rules(self) -> StructureNode:
        if self.node_type is NodeType.ROOT:
            if self.parent_id is not None:
                raise ValueError(f"{self.node_id}: ROOT 에 parent_id 가 있다")
            if self.level != 0:
                raise ValueError(f"{self.node_id}: ROOT 는 level 0 이다")
        elif self.parent_id is None:
            raise ValueError(f"{self.node_id}: ROOT 가 아니면 parent_id 가 있어야 한다")
        return self

    @model_validator(mode="after")
    def _match_needs_score(self) -> StructureNode:
        # 붙였다면서 점수가 없으면 임계값을 바꿔도 재평가를 못 한다
        if self.matched_element_id and self.match_score is None:
            raise ValueError(f"{self.node_id}: 매칭했으면 match_score 를 남긴다")
        return self


class DocumentStructure(StrictModel):
    """한 문서의 뼈대 전체. **direct membership 은 여기서만 검증된다** —

    노드 하나로는 "다른 노드에 같은 요소가 있나" 를 알 수 없기 때문이다.
    """

    document_id: str
    nodes: list[StructureNode] = Field(min_length=1)

    @model_validator(mode="after")
    def _tree_is_sound(self) -> DocumentStructure:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("node_id 가 중복된다")
        idset = set(ids)

        roots = [n for n in self.nodes if n.node_type is NodeType.ROOT]
        if len(roots) != 1:
            raise ValueError(f"ROOT 가 {len(roots)}개다 — 정확히 하나여야 한다")

        for n in self.nodes:
            if n.document_id != self.document_id:
                raise ValueError(f"{n.node_id}: document_id 가 다르다")
            if n.parent_id and n.parent_id not in idset:
                raise ValueError(f"{n.node_id}: 없는 parent_id '{n.parent_id}'")

        # ★ direct membership — 한 요소가 두 노드에 들어가면 안 된다
        seen: dict[str, str] = {}
        for n in self.nodes:
            for eid in n.element_ids:
                if eid in seen:
                    raise ValueError(
                        f"요소 '{eid}' 가 '{seen[eid]}' 와 '{n.node_id}' 양쪽에 있다 — "
                        f"element_ids 는 직접 소속만 담는다")
                seen[eid] = n.node_id

        # 순환 검사
        by_id = {n.node_id: n for n in self.nodes}
        for n in self.nodes:
            seen_path, cur = set(), n
            while cur.parent_id:
                if cur.node_id in seen_path:
                    raise ValueError(f"{n.node_id}: 부모 사슬에 순환이 있다")
                seen_path.add(cur.node_id)
                cur = by_id[cur.parent_id]
        return self

    def children(self, node_id: str) -> list[StructureNode]:
        return sorted((n for n in self.nodes if n.parent_id == node_id), key=lambda n: n.order)

    def descendant_elements(self, node_id: str) -> list[str]:
        """하위까지 훑어 요소를 모은다. **저장하지 않고 계산한다** (D-018)."""
        out: list[str] = []
        stack = [node_id]
        by_parent: dict[str | None, list[StructureNode]] = {}
        for n in self.nodes:
            by_parent.setdefault(n.parent_id, []).append(n)
        by_id = {n.node_id: n for n in self.nodes}
        while stack:
            nid = stack.pop()
            node = by_id.get(nid)
            if node is None:
                continue
            out.extend(node.element_ids)
            stack.extend(c.node_id for c in by_parent.get(nid, []))
        return out


class StructureSourceBase(ABC):
    """구조 출처 어댑터. `registry.register("section_source", <이름>)` 로 등록한다."""

    origin: StructureOrigin

    @abstractmethod
    def build(self, source_path: str | Path, document_id: str,
              artifact: Any = None) -> DocumentStructure:
        """구조를 돌려준다. **구조가 없어도 ROOT 하나는 낸다.**

        읽을 수 없으면 예외를 던진다 — 빈 결과로 실패를 숨기지 않는다.

        🔴 **`artifact` 가 이 계약의 요점이다** `[실측 2026-09-17]`. 전에는 원본 경로만 받아서
        어댑터가 **파일을 다시 열어야** 했다. 그러면 파서가 이미 뽑아둔 `ParsedArtifact.outline`
        을 쓸 방법이 없다 — 실제로 markdown 파서가 heading 을 outline 으로 줬는데
        **받을 자리가 없어 버려졌다.** 포맷 문제가 아니라 **입력 계약 문제**였다.

        ⇒ 파싱본에서 구조를 만드는 어댑터(`parsed_outline`)는 `artifact` 만 보고,
        원본을 다시 읽어야 하는 어댑터(`pdf_outline`)는 `source_path` 를 본다.
        """
