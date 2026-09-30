"""파싱본의 목차 → `DocumentStructure`. **포맷을 모른다.**

🔴 **이 어댑터 하나가 여러 포맷을 연다** — markdown `#` · DOCX 제목 스타일 · HWP 절 ·
HTML `h1~h6` 는 전부 파서가 `ParsedArtifact.outline` 으로 내놓을 수 있다.
전에는 구조 어댑터가 **원본 파일 경로만** 받아서 그걸 쓸 방법이 없었고,
markdown 파서가 heading 을 줬는데도 **버려졌다** `[실측 2026-09-17]`.

▲ **출처(`origin`)를 지어내지 않는다.** 파서가 어디서 뽑았는지는 파서만 안다 —
생성자로 받고 기본값은 `DOC_STYLE`(제목 스타일·마크다운 `#`) 이다.
"""
from __future__ import annotations

from pathlib import Path

from rag import registry
from rag.schema.locator import Locator
from rag.structure.base import (DocumentStructure, NodeType,
                                StructureNode, StructureOrigin, StructureSourceBase)


@registry.register("section_source", "parsed_outline")
class ParsedOutlineSource(StructureSourceBase):
    """`ParsedArtifact.outline` 을 트리로 세운다. **원본 파일을 열지 않는다.**"""

    origin = StructureOrigin.DOC_STYLE

    def __init__(self, origin: StructureOrigin | None = None, unit: str = "page") -> None:
        if origin is not None:
            self.origin = origin
        self.unit = unit                      # 이 코퍼스의 위치 단위

    def build(self, source_path: str | Path, document_id: str,
              artifact: object = None) -> DocumentStructure:
        if artifact is None:
            # 🔴 조용히 ROOT 만 내지 않는다 — 그러면 "구조가 없다" 와 "잘못 불렀다" 가 같아진다
            raise ValueError("parsed_outline: artifact 가 필요하다 "
                             "(파싱본의 outline 을 읽는 어댑터다)")
        root = StructureNode(node_id=f"{document_id}::root", document_id=document_id,
                             node_type=NodeType.ROOT, title=None, parent_id=None,
                             level=0, order=0, source=self.origin)
        nodes = [root]
        # level → 그 레벨의 **마지막 노드**. 다음 하위 항목의 부모가 된다
        last: dict[int, str] = {0: root.node_id}
        order: dict[str, int] = {}

        entries = list(getattr(artifact, "outline", None) or [])
        for i, e in enumerate(entries):
            lv = max(1, int(e.level))
            # 🔴 **레벨이 건너뛸 수 있다** (`#` 다음 `###`). 있는 것 중 가장 가까운 상위를 쓴다 —
            # 없는 부모를 만들면 트리 검증이 터지고, 루트에 붙이면 계층이 뭉갠다
            parent = next((last[k] for k in range(lv - 1, -1, -1) if k in last), root.node_id)
            order[parent] = order.get(parent, -1) + 1
            nid = f"{document_id}::n{i}"
            nodes.append(StructureNode(
                node_id=nid, document_id=document_id, node_type=NodeType.SECTION,
                title=e.title, parent_id=parent, level=lv, order=order[parent],
                source=self.origin,
                locator=self._locator(e, artifact)))
            last[lv] = nid
            for k in [k for k in last if k > lv]:     # 더 깊은 레벨은 끊긴다
                del last[k]
        return DocumentStructure(document_id=document_id, nodes=nodes)

    def _locator(self, entry: object, artifact: object = None) -> Locator | None:
        """목차 줄 → 통합 `Locator` (P-064 · 3e).

        전에는 구조 전용 `LocatorUnit` 이 닫혀 있어 **쪽·슬라이드·시트만** 담겼고, HTML·MD 목차는
        위치를 **버렸다**(None). 이제 정수 순번이 있으면 코퍼스 unit 으로, 없고 ref 만 있으면 **파서가
        밝힌 블록 단위**(`RawUnit.element_unit` — HTML `dom` · MD `block`)로 담는다.
        ▲ ref 만 있는 목차에 코퍼스 unit(`page` 기본값)을 붙이면 "쪽" 이라고 거짓말하게 된다.
        """
        idx = getattr(entry, "page_no", None)
        ref = (getattr(entry, "ref", None) or "").strip() or None
        if idx is not None:
            return Locator(unit=self.unit, index=idx, ref=ref)
        if ref is None:
            return None
        units = {u.element_unit for u in (getattr(artifact, "raw_units", None) or [])}
        # 그릇 단위가 하나로 정해질 때만 쓴다. 여럿이거나 없으면 지어내지 않고 위치를 비운다
        return Locator(unit=units.pop(), ref=ref) if len(units) == 1 else None


__all__ = ["ParsedOutlineSource"]
