"""HTML 파서 — 정규 스위트 안으로 (이월 "패키징·bs4"). 전엔 bs4 가 테스트 환경에 없어 실물 게이트 1회성이었다."""
from __future__ import annotations

from pathlib import Path

from rag.normalize.build import build_elements
from rag.parsers.html import HtmlParser
from rag.schema.document import RawDocument

HTML = """<html><body><main>
<h1>제목</h1><p>첫 문단이다.</p>
<h2>둘째</h2><p>둘째 문단.</p>
<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>
<script>ignored()</script>
</main></body></html>"""


def _parse(tmp_path):
    p = tmp_path / "x.html"
    p.write_text(HTML, encoding="utf-8")
    doc = RawDocument(document_id="d", source_path=str(p), source_filename_raw="x.html",
                      content_hash="sha256:0", mime_type="text/html")
    return HtmlParser().parse(doc, p), doc


def test_html_is_one_document_unit_with_dom_refs(tmp_path):
    art, doc = _parse(tmp_path)
    assert art.status.value == "ok" and art.raw_pages == [] and len(art.raw_units) == 1
    u = art.raw_units[0]
    assert (u.locator.unit, u.locator.ref, u.element_unit) == ("document", "d", "dom")
    kinds = [b.block_type for b in u.blocks]
    assert kinds == ["heading", "text", "heading", "text", "table"]
    assert all(b.extra["ref"].startswith("html>body>main>") for b in u.blocks)
    assert [o.ref is not None and o.page_no is None for o in art.outline] == [True, True]


def test_html_elements_have_no_page(tmp_path):
    art, doc = _parse(tmp_path)
    els = build_elements(art, doc)
    assert len(els) == 5 and all(e.page_no is None and e.unit == "dom" and e.ref for e in els)
    assert "ignored" not in "".join((e.text or "") for e in els)
