"""`<caption>` 은 **표 자체의 일부**다 — 직렬화 첫 줄에 `[caption] …` 로 실린다 (P0-6 ⑥b · 2026-09-29).

▲ 이 파일은 원래 "버려지는 것이 보고된다" 만 고정했다(C-6). `[2026-09-29 실측]` kari 4/4 표의 제목·시점이
검색 입력에서 통째로 빠져 있어 **포함**으로 결정했다. P0-5 가 붙이는 주변 CAPTION element 와는 다른 것이다.

🔴 **왜 이 테스트가 있나** — `_layout()` 은 `<tr>` 만 순회해서 `<caption>` 을 한 번도 안 읽는다.
Base·N·단위를 caption 에 넣어 두었더니 **모집단 정보가 청크 본문에 한 글자도 안 실렸고**,
표 감사의 *"숫자 105→98"* 로 뒤늦게 드러났다. 그때까지 **버린다는 사실이 어디에도 없었다.**

▲ 이 테스트는 *"caption 을 본문에 실어야 한다"* 를 주장하지 않는다 — 그건 설계 선택이다.
**"버려지는 것이 보고된다"** 만 고정한다 (C-6 이 요구한 최소선).
"""
from __future__ import annotations

from rag.chunkers.table_text import CAPTION_PREFIX, table_caption, serialize

WITH_CAPTION = (
    "<table><caption>Base: 1204 · 단위: %</caption>"
    "<tr><th>구분</th><th>A</th></tr>"
    "<tr><td>값</td><td>12</td></tr></table>"
)
NO_CAPTION = "<table><tr><th>구분</th><th>A</th></tr><tr><td>값</td><td>12</td></tr></table>"


def test_serialize_puts_caption_on_the_first_line():
    """caption 은 표의 일부다 — 첫 줄, 표식 붙여서. 행 직렬화는 전과 같다."""
    out = serialize(WITH_CAPTION).splitlines()
    assert out[0] == f"{CAPTION_PREFIX}Base: 1204 · 단위: %"
    assert out[1:] == ["구분 | A", "값 | 12"]


def test_serialize_without_caption_is_unchanged():
    """caption 없는 표(R4 19/19)는 한 바이트도 안 바뀐다 — 기존 색인이 유효한 이유."""
    assert serialize(NO_CAPTION) == "구분 | A\n값 | 12"


def test_dropped_caption_reports_the_text():
    """버려지는 내용을 **그대로** 돌려준다 — `loss` 가 화면에 찍을 수 있어야 한다."""
    assert table_caption(WITH_CAPTION) == "Base: 1204 · 단위: %"


def test_dropped_caption_is_empty_when_absent():
    """🔴 **"없다" 와 "안 쟀다" 를 가른다** — caption 이 없는 표에서 0 이 나와야 한다."""
    assert table_caption(NO_CAPTION) == ""
    assert table_caption("") == ""


def test_dropped_caption_strips_markup():
    """caption 안의 태그는 벗긴다 — 화면에 태그를 찍지 않는다."""
    assert table_caption("<table><caption>N=<b>30</b> 미만</caption><tr><td>x</td></tr></table>") \
        == "N=30 미만"


def test_dropped_caption_survives_attributes_and_newlines():
    """속성·줄바꿈이 있어도 잡는다 — 파서 출력은 정렬돼 있지 않다."""
    html = '<table>\n  <caption class="t">\n  단위: 만명\n  </caption>\n<tr><td>x</td></tr></table>'
    assert table_caption(html) == "단위: 만명"
