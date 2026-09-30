"""표 직렬화 — **병합된 값이 자기 행을 잃지 않는다.** (RUNBOOK §2 게이트)

🔴 **왜 생겼나 `[실측 2026-09-17]`** — `<td rowspan="6">미국</td>` 아래 5행에
**"미국" 이 없었다.** 값은 살아 있는데 **그 값이 어느 구분에 속하는지가 사라진다** —
검색에서 "미국 행정명령" 이 그 행에 안 걸린다. 실측 표 10개 중 2개가 그랬다.

`rowspan` 은 **값을 복제**하고 `colspan` 은 **자리만 차지한다** — 둘은 다른 일이다.
"""
from __future__ import annotations

import pytest

from rag.chunkers.table_text import logical_widths, parse_rows, serialize

SPAN = ('<table>'
        '<tr><th>구분</th><th colspan="4">주요 내용</th></tr>'
        '<tr><td rowspan="3">미국</td><td colspan="4">A</td></tr>'
        '<tr><td colspan="4">B</td></tr>'
        '<tr><td colspan="4">C</td></tr>'
        '</table>')
PLAIN = ('<table><tr><th>항목</th><th>값</th></tr>'
         '<tr><td>용량</td><td>1.2 L</td></tr>'
         '<tr><td>전력</td><td>1500 W</td></tr></table>')


def test_rowspan_value_repeats_on_following_rows():
    rows = [cells for _h, cells in parse_rows(SPAN)]
    assert [r[0] for r in rows[1:]] == ["미국", "미국", "미국"], \
        "병합된 구분값이 아래 행에 없다 — 그 행은 자기가 무엇에 속하는지 모른다"


def test_colspan_text_appears_once():
    # 자리는 4칸이지만 텍스트는 한 번이다 — 반복하면 본문이 부풀고 검색이 흐려진다
    rows = [cells for _h, cells in parse_rows(SPAN)]
    assert rows[1] == ["미국", "A"]


def test_logical_width_is_uniform_when_source_is_sound():
    # 🔴 헤더와 값의 대응은 **논리 열 수**로만 판정된다 (텍스트 셀 수가 아니라)
    assert logical_widths(SPAN) == [5, 5, 5, 5]


def test_plain_table_is_untouched():
    # 병합이 없으면 전과 같아야 한다 — 회귀
    assert logical_widths(PLAIN) == [2, 2, 2]
    assert serialize(PLAIN).splitlines() == ["항목 | 값", "용량 | 1.2 L", "전력 | 1500 W"]


def test_rowspan_and_colspan_together():
    """한 셀이 두 방향으로 병합될 때 — 아래 행의 **열 위치가 밀린다.**"""
    html = ('<table>'
            '<tr><td rowspan="2" colspan="2">머리</td><td>X</td></tr>'
            '<tr><td>Y</td></tr></table>')
    rows = [c for _h, c in parse_rows(html)]
    assert rows[0] == ["머리", "X"]
    assert rows[1] == ["머리", "머리", "Y"], "두 칸을 차지하므로 Y 는 3번째 자리다"
    assert logical_widths(html) == [3, 3]


@pytest.mark.parametrize("html,want", [
    ("<table><tr><td>a</td></tr></table>", [1]),
    ("<table></table>", []),
])
def test_degenerate_tables(html, want):
    assert logical_widths(html) == want


def test_non_table_input_is_not_silently_dropped():
    # 표가 아닌 것이 들어오면 **태그만 벗겨 돌려준다.** 조용히 버리지 않는다
    assert serialize("<div>그냥 글</div>") == "그냥 글"


# ── P0-6 ⑥a — `<br>` 는 셀 안 값 경계다 ─────────────────────────────────────────────────
from rag.chunkers.table_text import INTRACELL_SEP, strip_markup


def test_br_inside_a_cell_keeps_value_boundaries():
    """`[2026-09-29 실측]` R4 표 10: `<th>3,320<br>2,325<br>24</th>` 가 `3,3202,32524` 로 **붙었다**.
    태그를 빈 문자열로 벗기면 값 경계가 사라진다 — `<br>` 만 셀 안 구분자로 바꾼다."""
    html = "<table><tr><th>3,320<br>2,325<br>24</th><td>x</td></tr></table>"
    assert serialize(html) == f"3,320{INTRACELL_SEP}2,325{INTRACELL_SEP}24 | x"


@pytest.mark.parametrize("cell", ["a<br>b", "a<br/>b", "a<br />b", "a<BR>b", "a\n<br>\nb"])
def test_every_br_spelling_is_a_separator(cell):
    assert strip_markup(cell) == f"a{INTRACELL_SEP}b"


def test_br_at_edges_or_doubled_does_not_leave_dangling_separators():
    assert strip_markup("<br>a<br><br>b<br>") == f"a{INTRACELL_SEP}b"


def test_other_inline_tags_are_still_removed_without_spacing():
    """`<br>` 한정이다 — `<u>`·`<b>` 같은 인라인 태그를 공백으로 바꾸면 단어가 갈라진다
    (`test_chunkers.py` 의 `<div><u>제목</u> 본문</div> == 제목 본문` 이 그 회귀다)."""
    assert strip_markup("<div><u>제목</u> 본문</div>") == "제목 본문"
    assert strip_markup("총<b>괄</b>") == "총괄"
