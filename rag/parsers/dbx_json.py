"""Databricks `ai_parse_document` 결과(JSON)를 받는 파서 어댑터.

**파싱 자체는 이 kit 밖에서 일어난다** — `ai_parse_document` 는 Databricks SQL 함수라
워크스페이스 안에서만 돈다. 여기는 그 **결과를 계약으로 옮기는 자리**다.

🔴 **파싱본 위치를 하드코딩하지 않는다.** `RawDocument.metadata["parsed_path"]` 로 받는다 —
`runners/_corpus.py` 가 `observed/2026-09-07_databricks-parse` 와 판본 5개를 박아두는 바람에
다른 코퍼스에 못 쓰게 됐던 것이 이 결합이다. 그 파일은 이 어댑터가 대신한다.

응답 규격
    document.elements[] = {id, type, content, description, confidence,
                           bbox: [{coord: [x0, top, x1, bottom], page_id}]}
    document.pages[]    = {id, image_uri}          ← 본문이 없다. 위치만 준다
    ▲ `page_id` 는 **0-based** 다. 1-based 로 고쳐 담는다 — 계약이 1-based 다
"""
from __future__ import annotations

import json
from pathlib import Path

from rag import registry
from rag.parsers.base import ParserBase
from rag.schema.document import (ParsedArtifact, ParsedBlock, ParserStatus,
                                 RawDocument, RawPage, RawUnit)


#: 좌표 frame 이름 — **이 어댑터의 지식**이다 (포맷 결합 정리 · 2026-09-29, 전엔 `rag/normalize/build.py` 에 있었다).
#: 같은 producer 라도 입력 형식에 따라 frame 이 다르다 — 그래서 producer 이름 하나로 뭉개지 않는다
from rag.schema.element import IMAGE_NATIVE, PDF_RENDER   # frame 이름은 스키마 어휘 · 판정만 여기

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def coordinate_space_for(cfg: dict) -> str | None:
    """`parser_config` 계보에서 frame 을 **복원**한다. 추측하지 않는다.

    `source` 가 `*.ai_parse.json`(Databricks 좌표) 이고 `volume`(ai_parse 에 **실제로 넣은 파일**)의
    확장자가 이미지면 `IMAGE_NATIVE`, `.pdf` 면 `PDF_RENDER`, 그 밖은 `None`(모른다).
    새 파싱본은 `parse()` 가 이 값을 `coordinate_space` 로 **선언**한다 — 옛 파싱본(선언 없음)은
    `rag/normalize/build.py:coordinate_space_of` 가 계보(parser_id)를 보고 여기로 온다.
    """
    cfg = cfg or {}
    if not str(cfg.get("source") or "").endswith(".ai_parse.json"):
        return None
    vol = str(cfg.get("volume") or "").lower()
    if vol.endswith(_IMAGE_SUFFIXES):
        return IMAGE_NATIVE
    if vol.endswith(".pdf"):
        return PDF_RENDER
    return None


@registry.register("parser", "databricks_json")
class DatabricksJsonParser(ParserBase):
    """이미 파싱된 결과를 읽는다. **원본 PDF 를 열지 않는다.**"""

    parser_id = "databricks/ai_parse_document"

    @classmethod
    def coordinate_space_for(cls, parser_config: dict) -> str | None:
        return (parser_config or {}).get("coordinate_space") or coordinate_space_for(parser_config)
    parser_version = "1"

    def can_parse(self, doc: RawDocument) -> bool:
        # 파싱본이 **실제로 있을 때만** 맡는다. 없는데 맡으면 다른 파서 차례를 가로챈다
        p = doc.metadata.get("parsed_path")
        return bool(p) and Path(p).is_file()

    def parse(self, doc: RawDocument, path: Path) -> ParsedArtifact:
        pid = self.parsed_id(doc)
        src = Path(doc.metadata.get("parsed_path") or path)
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED, error=f"{type(e).__name__}: {e}")

        # 저장본이 도구 래퍼({pages,text,raw,...})일 수도, 원본 응답일 수도 있다
        document = (data.get("raw") or data).get("document") or {}
        elements = document.get("elements") or []
        if not elements:
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED,
                                  error=f"{src.name}: document.elements 가 비었다")

        by_page: dict[int, list[ParsedBlock]] = {}
        # 🔴 **쪽을 모르는 element 는 1쪽이 아니다** (P-064 · 3c). 전에는 bbox 가 없으면
        # `page_id` 기본값 0 → 1쪽으로 **조용히** 들어갔다. 모르는 위치를 지어내지 않고 따로 모은다
        # (실측 2026-09-28: 벤더 파일 5개 629 element 중 0건 — 방어 코드다)
        orphans: list[ParsedBlock] = []
        for e in elements:
            boxes = e.get("bbox") or []
            first = boxes[0] if boxes else {}
            pid0 = first.get("page_id")
            content = e.get("content")
            is_table = e.get("type") == "table"
            bucket = orphans if pid0 is None else by_page.setdefault(int(pid0) + 1, [])  # 0-based → 1-based
            bucket.append(ParsedBlock(
                block_type=str(e.get("type") or "text"),
                # 쪽을 모르면 좌표도 놓을 평면이 없다 — 버리지 않되 싣지도 않는다
                bbox=[float(v) for v in first["coord"]] if first.get("coord") and pid0 is not None else None,
                # 표도 원어 그대로 둔다 — HTML 로 만드는 것은 층 3 의 일이다
                text=None if is_table else content,
                html=content if is_table else None,
                # 🔴 파서만 아는 신호는 **버리지 않고 여기 담는다.** 층 3 이 옮길 몫이다
                extra={"ref": f"el:{e.get('id')}",
                       "confidence": e.get("confidence"),
                       "description": e.get("description")},
            ))

        # 🔴 **element 가 없는 쪽은 RawPage 를 만들지 않는다.** 표지·간지가 그렇다.
        # 빈 페이지를 넣으면 계약(`text 와 blocks 가 모두 없다`)에 걸리고, 억지로 빈 문자열을
        # 넣으면 **"내용이 없다" 와 "파서가 못 읽었다" 가 같아진다.**
        pages = [RawPage(page_no=n, blocks=by_page[n]) for n in sorted(by_page)]
        declared = len(document.get("pages") or [])
        return ParsedArtifact(
            parsed_id=pid, document_id=doc.document_id,
            parser_id=self.parser_id, parser_version=self.parser_version,
            # 🔴 **손실을 재려면 파서 이전 수가 남아야 한다.** 여기 안 적으면 하류가
            # 벤더 원본을 다시 열어야 하고, 그러면 파싱본이 정본이 아니게 된다
            parser_config={"source": src.name, "declared_pages": declared,
                           "source_elements": len(elements)},
            status=ParserStatus.OK,
            raw_pages=pages,
            # 쪽 모르는 element 의 그릇 — 위치 `None`. 블록의 `el:{id}` 는 **벤더 출력 안의** 식별자라
            # 원문 위치가 아니므로 단위를 `element` 로 밝힌다. 순서는 쪽 그릇들 **뒤**(units() 계약)
            raw_units=[RawUnit(locator=None, element_unit="element", blocks=orphans)] if orphans else [],
            outline=[],     # ai_parse 는 목차를 안 준다. **만들어내지 않는다** — 없는 것도 사실이다
        )


__all__ = ["DatabricksJsonParser"]
