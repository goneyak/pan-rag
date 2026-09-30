"""축 ① — 구조 출처. 문서의 뼈대를 어디서 얻나.

**청커 안에 넣지 않는다.** 어디서 얻었는지가 실험 변수이고, 무엇을 썼는지가
`Chunk.section_source` 에 기록돼야 한다 (D-017).

🔴 **포맷을 모르는 어댑터가 먼저다** — `parsed_outline` 은 파싱본의 `outline` 만 보므로
markdown `#` · DOCX 제목 스타일 · HWP 절 · HTML `h1~h6` 가 **한 경로**를 탄다.
포맷 고유 구현(`pdf/` 북마크 · `ppt/` 레이아웃 · `docx/`)은 그 포맷이 **자기만 아는 것**을
줄 때만 따로 만든다.
"""

from rag.schema.locator import Locator          # 통합 위치 (P-064) — 구조 전용 Locator 는 폐기
from rag.structure.base import (DocumentStructure, NodeType,
                                StructureNode, StructureOrigin, StructureSourceBase)
from rag.structure.parsed_outline import ParsedOutlineSource   # noqa: F401  등록 부수효과
from rag.structure.resolver import StructureResolver, MatchReport, assign_elements

__all__ = ["StructureNode", "DocumentStructure", "StructureSourceBase", "StructureOrigin",
           "NodeType", "Locator", "ParsedOutlineSource", "StructureResolver", "MatchReport", "assign_elements"]
