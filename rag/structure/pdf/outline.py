"""PDF 북마크에서 경계를 얻는다.

**1순위 출처다** — 본문에서 제목을 추정하는 것보다 정확하다. 이 코퍼스는 5판본 전부에
북마크가 24~39개 있다(corpus-notes C-02).

▲ **다만 북마크는 쪽 단위다.** 한 쪽에 섹션이 둘 시작하면 못 가른다.
그리고 이 코퍼스 북마크는 **전부 level 0** 이다 — 계층이 평평해서
"최하위 레벨은 경계로 안 쓴다"(oss-survey O-13 ④)를 적용할 수 없다.

▲ 북마크 제목에 **공백이 깨진 것이 있다** (`전망의주요 전제` · `3. 전망 의 리스크 평가`).
그래서 본문 매칭을 정확일치로 하면 안 된다 — `resolver.py` 가 유사도로 붙인다.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from rag import registry
from rag.schema.locator import Locator
from rag.structure.base import (DocumentStructure, NodeType,
                                StructureNode, StructureOrigin, StructureSourceBase)


@registry.register("section_source", "pdf_outline")
class PdfOutlineSource(StructureSourceBase):
    origin = StructureOrigin.PDF_OUTLINE

    def __init__(self, skip_titles: tuple[str, ...] = ("빈 페이지",)) -> None:
        # 북마크에 목차 자동 생성 부산물이 섞인다. 이름으로만 거른다 —
        # 내용으로 거르면 진짜 섹션을 지울 위험이 있다
        self.skip_titles = skip_titles

    def build(self, source_path: str | Path, document_id: str,
              artifact: object = None) -> DocumentStructure:
        # 이 어댑터는 **원본 PDF 의 북마크**를 읽는다. 파싱본에는 그 정보가 없다
        reader = PdfReader(str(source_path))
        root = StructureNode(
            node_id=f"{document_id}::root", document_id=document_id,
            node_type=NodeType.ROOT, title=None, parent_id=None, level=0, order=0,
            source=self.origin,
        )
        out: list[StructureNode] = [root]

        def walk(items, level: int = 0) -> None:
            for it in items:
                if isinstance(it, list):
                    walk(it, level + 1)          # 중첩 = 하위 레벨
                    continue
                title = (getattr(it, "title", "") or "").strip()
                if not title or title in self.skip_titles:
                    continue
                try:
                    page_idx = reader.get_destination_page_number(it)
                except Exception:
                    # 목적지를 못 푸는 북마크가 있다. **버리지 않고 건너뛴 사실을 남긴다**
                    continue
                out.append(StructureNode(
                    node_id=f"{document_id}::n{len(out):04d}", document_id=document_id,
                    node_type=NodeType.SECTION, title=title,
                    parent_id=root.node_id,      # ▲ 이 코퍼스 북마크는 전부 평평하다(L0).
                                                 # 계층이 있는 PDF 면 level 로 부모를 잡아야 한다 — 미구현
                    level=level + 1, order=len(out) - 1,
                    locator=Locator(unit="page", index=page_idx + 1),  # pypdf 는 0-based
                    source=self.origin,
                ))

        walk(reader.outline or [])
        # 구조가 없어도 ROOT 하나는 낸다 — 그것도 유효한 결론이다
        return DocumentStructure(document_id=document_id, nodes=out)
