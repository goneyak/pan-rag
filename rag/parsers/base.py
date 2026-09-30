"""층 1~2 — 파서 어댑터의 계약.

**파서는 통일하지 않는다.** 원시 출력을 `ParsedArtifact` 에 그대로 담고,
공통 형태로 합치는 일은 층 3(`rag/normalize/`)이 한다. 그 경계를 흐리면
"파서가 그렇게 줬다" 와 "우리가 그렇게 바꿨다" 가 구분되지 않는다.

🔴 **조용한 실패를 금지한다** — 못 읽었으면 `status=failed` 에 `error` 원문을 담는다.
빈 문자열을 뱉으면 "문서에 내용이 없다" 와 "파서가 죽었다" 가 같아진다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from rag.schema.document import ParsedArtifact, RawDocument


class ParserBase(ABC):
    """파서 하나. `registry.register("parser", <이름>)` 로 등록한다.

    `parser_id` 와 `parser_version` 은 **재현의 닻이다.** 로직을 고치면 버전을 올린다 —
    안 올리면 옛 결과와 새 결과가 같은 이름으로 섞인다.
    """

    parser_id: str = "base"
    parser_version: str = "0"

    @abstractmethod
    def can_parse(self, doc: RawDocument) -> bool:
        """이 문서를 맡을 수 있나. **mime 과 확장자 둘 다 본다** — 하나만 믿지 않는다."""

    @abstractmethod
    def parse(self, doc: RawDocument, path: Path) -> ParsedArtifact:
        """읽어서 원시 출력을 담는다. 실패해도 **예외가 아니라 `status=failed`** 로 돌려준다."""

    def parsed_id(self, doc: RawDocument, v: int = 1) -> str:
        return f"{doc.document_id}::{self.parser_id}::v{v}"

    @classmethod
    def coordinate_space_for(cls, parser_config: dict) -> str | None:
        """이 파서의 옛 파싱본(frame 선언이 없는 것)에서 좌표 frame 을 **복원**한다. 기본은 선언값만.
        어댑터가 계보(원본 확장자 등)로 복원할 수 있으면 덮어쓴다 — `dbx_json` 참조. 추측하지 않는다.
        정규화 층은 이 훅만 부른다(`registry.parser_for_id` 로 찾아서) — 파서 이름을 몰라야 한다."""
        return (parser_config or {}).get("coordinate_space") or None


__all__ = ["ParserBase"]
