"""Markdown 파서 — **의존성 0.**

🔴 **첫 파서를 PDF 로 잡지 않은 이유.** PDF 는 쪽이 있어서 `page` 길을 또 탄다.
Markdown 은 **쪽이 없다.** 그래서 이 파서가 도는 것이 곧 위치 계약(P-003)의
`ref` 경로가 실제로 산다는 증거다. 코퍼스 없이 kit 만 받은 사람이 첫날
돌려볼 수 있는 것이기도 하다.

**표를 파싱하지 않는다** — GFM 표는 `block_type="table"` 로 표시만 하고 원문을
그대로 둔다. 표 구조화는 레이아웃 파서의 일이고, 여기서 흉내내면 *"파서가 그렇게 줬다"* 가
거짓이 된다.
"""
from __future__ import annotations

import re
from pathlib import Path

from rag import registry
from rag.parsers.base import ParserBase
from rag.schema.document import (Locator, OutlineEntry, ParsedArtifact, ParsedBlock,
                                 ParserStatus, RawDocument, RawUnit)

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")


@registry.register("parser", "markdown")
class MarkdownParser(ParserBase):
    """블록 단위로 가른다 — 빈 줄이 경계다.

    🔴 **쪽이 없으므로 쪽을 만들지 않는다** (P-064 · 3c). 문서 전체가 `RawUnit` 하나
    (`Locator(unit="document", ref=document_id)`)이고, 블록 위치는 `extra["ref"]="block:{i}"` —
    층 3 이 `unit="block"` 으로 옮긴다. **`section` 이 아니다** — 이 파서는 빈 줄로 블록을 가를 뿐
    섹션을 만들지 않는다. 섹션은 구조 층(outline → `parsed_outline`)의 일이다.
    """

    parser_id = "markdown"
    parser_version = "1"
    SUFFIXES = (".md", ".markdown", ".mdown")

    def can_parse(self, doc: RawDocument) -> bool:
        # mime 과 확장자 둘 다 본다 — 둘 중 하나만 맞아도 맡는다. 어느 쪽도 늘 신뢰할 수 없다
        return (doc.mime_type in ("text/markdown", "text/x-markdown")
                or Path(doc.source_filename_raw).suffix.lower() in self.SUFFIXES)

    def parse(self, doc: RawDocument, path: Path) -> ParsedArtifact:
        pid = self.parsed_id(doc)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            # 🔴 예외를 삼키지 않는다. 원문 그대로 남긴다 — 요약하면 진단이 지워진다
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED, error=f"{type(e).__name__}: {e}")

        blocks, outline = self._split(text)
        if not blocks:
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED,
                                  error=f"{path.name}: 블록이 하나도 안 나왔다 (빈 파일인가)")

        return ParsedArtifact(
            parsed_id=pid, document_id=doc.document_id,
            parser_id=self.parser_id, parser_version=self.parser_version,
            parser_config={"split": "blank_line", "tables": "raw"},
            status=ParserStatus.OK,
            raw_units=[RawUnit(locator=Locator(unit="document", ref=doc.document_id),
                               element_unit="block", text=text, blocks=blocks)],
            outline=outline,
        )

    def _split(self, text: str) -> tuple[list[ParsedBlock], list[OutlineEntry]]:
        """빈 줄로 가르고 종류만 붙인다. **`extra["ref"]` 가 위치다** — 쪽이 없으니까."""
        blocks: list[ParsedBlock] = []
        outline: list[OutlineEntry] = []
        for i, raw in enumerate(re.split(r"\n\s*\n", text)):
            body = raw.strip()
            if not body:
                continue
            first = body.splitlines()[0]
            if m := HEADING.match(first):
                kind = "heading"
                # 🔴 **`#` 는 마크업이지 본문이 아니다** `[실측 2026-09-17]`. 전에는 `outline` 에는
                # 제목만 넣고 `blocks` 에는 `## 1. 개요` 를 그대로 담아 **같은 파서 안에서 불일치**였다.
                # 그 결과 구조 매칭이 20%밖에 안 붙었다 — 제목과 본문이 다른 문자열이라서다.
                # ▲ 통일이 아니라 **마크업 제거**다. pypdf 가 PDF 내부 명령어를 안 주는 것과 같다
                body = m.group(2)
                # 목차 줄은 **그 제목 블록**을 가리킨다 — 본문 블록의 ref 와 같은 값
                outline.append(OutlineEntry(level=len(m.group(1)), title=m.group(2), ref=f"block:{i}"))
            elif TABLE_ROW.match(first):
                kind = "table"          # 구조화하지 않는다. 원문 그대로 둔다
            else:
                kind = "text"
            blocks.append(ParsedBlock(
                block_type=kind, text=body,
                # 위치를 여기서 박는다. 층 3 이 `NormalizedElement.ref` 로 옮긴다
                extra={"ref": f"block:{i}", "order": len(blocks)}))
        return blocks, outline


__all__ = ["MarkdownParser"]
