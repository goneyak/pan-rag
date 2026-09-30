"""HTML 파서 — **의존성 `beautifulsoup4` + `lxml`.**

🔴 **본문 추출기(trafilatura · readability)를 쓰지 않았다.** 웹 RAG 에서는 그쪽이
관례지만, 그것들은 네비게이션·푸터를 **파싱 단계에서 버린다.** 그러면 층 3 의
`EligibilityOutcome` 이 *"규칙으로 뺀 것"* 과 *"원래 없던 것"* 을 가를 수 없다 —
리포트가 거짓 수를 내는 바로 그 사고(P-015)다.
⇒ **파서는 다 담는다. 무엇을 뺄지는 규칙 층이 값으로 판정한다.**

▲ **`<script>`·`<style>`·`<noscript>` 만 지운다.** 이건 본문 취사선택이 아니라
**텍스트가 아닌 것**을 지우는 일이다 — 실행 코드와 스타일 선언은 사람이 읽는 내용이 아니다.

**표를 구조화하지 않는다** — `<table>` 을 통째로 `ParsedBlock.html` 에 원문 그대로
담는다. 여기서 행·열을 해석하면 *"파서가 그렇게 줬다"* 가 거짓이 된다 (markdown 파서와 같은 규율).
"""
from __future__ import annotations

import re
from pathlib import Path

# 🔴 **모듈 최상단에서 import 한다** — `databricks.py` 와 같은 자리다 `[판단 2026-09-18]`.
# 처음엔 `parse()` 안에서 지연 import 했는데, 그러면 bs4 가 없어도 **파서가 등록된다** —
# `registry.available('parser')` 에 `html` 이 뜨고 돌리면 실패한다.
# 그건 `./run.sh parts` 가 가르려는 *"미구현"* 과 *"설치 안 됨"* 을 도로 뭉갠다.
# 여기서 실패해야 `rag/parsers/__init__.py` 가 `unavailable` 에 사유를 남긴다.
from bs4 import BeautifulSoup

from rag import registry
from rag.parsers.base import ParserBase
from rag.schema.document import (Locator, OutlineEntry, ParsedArtifact, ParsedBlock,
                                 ParserStatus, RawDocument, RawUnit)

# 텍스트를 들고 있는 말단 블록. **문서 순서대로** 순회한다
BLOCK_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6",
              "p", "li", "dt", "dd", "blockquote", "pre", "figcaption", "caption")
HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
# 실행 코드·스타일 — 사람이 읽는 텍스트가 아니다
DROP_TAGS = ("script", "style", "noscript", "template")


@registry.register("parser", "html")
class HtmlParser(ParserBase):
    """DOM 을 문서 순서로 훑어 블록으로 가른다.

    🔴 **쪽이 없으므로 쪽을 만들지 않는다** (P-064 · 3c). 문서 전체가 `RawUnit` 하나이고, 그 그릇의
    위치는 `Locator(unit="document", ref=document_id)` — "이 문서 전체" 라는 **아는** 위치다.
    블록 하나하나의 위치는 `extra["ref"]` 의 **DOM 경로**가 갖고, 층 3 이 `unit="dom"` 으로 옮긴다.
    ▲ 전에는 `RawPage.page_no` 가 필수라 `page_no=1` 을 지어냈고, 그 1 이 인용의 `p.1` 까지 내려갔다.
    """

    parser_id = "html"
    parser_version = "1"
    SUFFIXES = (".html", ".htm", ".xhtml")
    MIMES = ("text/html", "application/xhtml+xml")

    def can_parse(self, doc: RawDocument) -> bool:
        # mime 과 확장자 둘 다 본다 — 어느 쪽도 늘 신뢰할 수 없다 (markdown 파서와 같은 규율)
        return (doc.mime_type in self.MIMES
                or Path(doc.source_filename_raw).suffix.lower() in self.SUFFIXES)

    def parse(self, doc: RawDocument, path: Path) -> ParsedArtifact:
        pid = self.parsed_id(doc)

        def failed(msg: str) -> ParsedArtifact:
            # 🔴 조용한 실패를 금지한다 — 원문 그대로 남긴다. 요약하면 진단이 지워진다
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED, error=msg)

        try:
            # 바이트로 읽는다 — 인코딩 선언은 문서 안에 있고, bs4 가 그걸 본다.
            # 먼저 str 로 디코드하면 잘못된 인코딩 추정을 우리가 먼저 저지르게 된다
            raw = path.read_bytes()
        except OSError as e:
            return failed(f"{type(e).__name__}: {e}")

        try:
            soup = BeautifulSoup(raw, "lxml")
        except Exception as e:                     # lxml 부재·파싱 폭발 둘 다 여기로 온다
            return failed(f"{type(e).__name__}: {e}")

        for t in soup(list(DROP_TAGS)):
            t.decompose()

        blocks, outline = self._walk(soup)
        if not blocks:
            return failed(f"{path.name}: 블록이 하나도 안 나왔다 (빈 문서인가)")

        # 전체 텍스트도 같이 담는다 — 블록 순회가 놓친 것이 있는지 층 3 이 대조할 수 있다
        full_text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))

        return ParsedArtifact(
            parsed_id=pid, document_id=doc.document_id,
            parser_id=self.parser_id, parser_version=self.parser_version,
            parser_config={"backend": "beautifulsoup4/lxml",
                           "split": "block_tags",
                           "tables": "raw_html",
                           # 🔴 무엇을 지웠는지 선언한다. 안 적으면 "원래 없었다" 와 구분이 안 된다
                           "dropped_tags": ",".join(DROP_TAGS),
                           # ▲ 본문 추출을 **안 했다**는 사실 자체가 계약이다
                           "boilerplate_removal": "none"},
            status=ParserStatus.OK,
            # 그릇 = 문서 하나. 블록 위치 단위는 DOM 경로 — 파서가 실제로 관측한 단위만 적는다
            raw_units=[RawUnit(locator=Locator(unit="document", ref=doc.document_id),
                               element_unit="dom", text=full_text, blocks=blocks)],
            outline=outline,
        )

    # ── DOM 순회 ────────────────────────────────────────────────────────────
    def _walk(self, soup) -> tuple[list[ParsedBlock], list[OutlineEntry]]:
        """문서 순서로 블록을 뽑는다.

        **표는 통째로 하나**다. 표 안의 `<p>`·`<li>` 는 건너뛴다 — 안 그러면
        같은 글자가 표 블록과 문단 블록에 **두 번** 들어가고, 그게 §2 가 재려는
        *중복 렌더링* 그 자체가 된다.
        """
        blocks: list[ParsedBlock] = []
        outline: list[OutlineEntry] = []
        seen: set[int] = set()                     # 이미 어떤 블록에 흡수된 노드 (id 기준)

        # `<table>` 과 말단 블록을 한 번에 훑되 문서 순서를 유지한다
        for node in soup.find_all(("table",) + BLOCK_TAGS):
            if id(node) in seen:
                continue

            if node.name == "table":
                # 표 안의 모든 자손을 흡수 표시 — 중복 렌더링을 막는다
                for d in node.find_all(True):
                    seen.add(id(d))
                text = node.get_text(" ", strip=True)
                if not text:
                    continue                        # 레이아웃용 빈 표. 담을 내용이 없다
                blocks.append(ParsedBlock(
                    block_type="table",
                    text=text,
                    html=str(node),                 # 🔴 원문 그대로. 구조 해석은 층 3 의 일이다
                    extra={"ref": self._ref(node), "order": len(blocks)}))
                continue

            text = node.get_text(" ", strip=True)
            if not text:
                continue                            # 빈 태그는 블록이 아니다

            if node.name in HEADING_TAGS:
                kind = "heading"
                level = int(node.name[1])
                # 목차 줄도 쪽이 아니라 **DOM 경로**로 가리킨다 — 본문 블록과 같은 ref 다
                outline.append(OutlineEntry(level=level, title=text, ref=self._ref(node)))
            else:
                kind = "text"

            blocks.append(ParsedBlock(
                block_type=kind, text=text,
                extra={"ref": self._ref(node), "order": len(blocks),
                       "tag": node.name}))
        return blocks, outline

    @staticmethod
    def _ref(node) -> str:
        """DOM 경로 — **정수 순번이 없는 포맷의 위치는 `ref` 가 갖는다** (RUNBOOK 위치 계약).

        `html>body>main>div[2]>h3[1]` 꼴. 형제 중 **같은 태그** 기준 순번이라
        문서가 조금 바뀌어도 통째로 어긋나지 않는다.
        """
        parts: list[str] = []
        cur = node
        while cur is not None and getattr(cur, "name", None) not in (None, "[document]"):
            parent = cur.parent
            if parent is None or getattr(parent, "name", None) in (None, "[document]"):
                parts.append(cur.name)
                break
            same = [c for c in parent.find_all(cur.name, recursive=False)]
            idx = same.index(cur) + 1 if cur in same else 1
            parts.append(f"{cur.name}[{idx}]" if len(same) > 1 else cur.name)
            cur = parent
        return ">".join(reversed(parts))


__all__ = ["HtmlParser"]
