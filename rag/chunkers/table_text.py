"""표 HTML → 텍스트. **직렬화 규칙의 정본.**

🔴 **왜 하나여야 하나** — `block` 은 `table_html` 을 그대로 넣고 `record` 는 태그를
벗기고 있었다. 그러면 `block vs record` 결과가 달라도

    입도(표 전체 vs 행) 때문인지
    직렬화(HTML vs plain) 때문인지

**구분이 안 된다.** 비교축 자체가 오염되므로 청킹 실험 전에 닫는다.

**원본은 안 건드린다** — `NormalizedElement.table_html` 은 그대로 두고,
여기서는 **임베딩에 들어갈 텍스트**만 만든다. 원문이 필요하면 언제든 되돌아간다.

**보존하는 것 / 버리는 것**

| 보존 | 왜 |
|---|---|
| 행 경계 (`<tr>` → 줄바꿈) | 행이 레코드다 — 뭉치면 값이 어느 행 것인지 사라진다 |
| 셀 경계 (`<td>`·`<th>` → 구분자) | `2.0 (+0.2)` 이 어느 열인지가 의미다 |
| 헤더 여부 | `record` 가 헤더를 행마다 붙여야 한다 |
| HTML 엔티티 (`&lt;` → `<`) | 검색어와 안 맞는다 (실물에서 발견) |

| 버림 | 왜 |
|---|---|
| 나머지 마크업 (`<u>` · `<b>` · 속성) | 검색 신호가 아니다 |
| `colspan` 의 **칸 수** | 한 셀이 몇 열을 차지하는지. 텍스트로는 한 번만 나오는 게 맞다 |

🔴 **`rowspan` 은 이제 전파한다** `[실측 2026-09-17]`. 전에는 버렸고, 그래서
`<td rowspan="6">미국</td>` 아래 5행에 **"미국" 이 없었다** — 값은 살아 있는데
**그 값이 어느 구분에 속하는지가 사라진다.** 검색에서 "미국 행정명령" 이 그 행에 안 걸린다.
실측 표 10개 중 2개에서 행마다 열 수가 달랐고, 원인이 전부 이것이었다.
"""

from __future__ import annotations

import html as _html
import re

_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL = re.compile(r"<t([hd])([^>]*)>(.*?)</t[hd]>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_SPAN = re.compile(r"rowspan\s*=\s*[\"\']?(\d+)", re.I)
_COLSPAN = re.compile(r"colspan\s*=\s*[\"\']?(\d+)", re.I)

#: 셀 구분자. **바꾸면 기존 벡터가 전부 무효가 된다** — `content` 가 달라진다
CELL_SEP = " | "
#: 셀 **안** 값 구분자 — `<br>` 자리. `[2026-09-29 실측]` R4 표 10 의 `<th>3,320<br>2,325<br>24</th>` 가
#: 태그를 빈 문자열로 벗기는 바람에 `3,3202,32524` 로 **붙었다**. 줄바꿈(`\n`)으로 두면 "한 행 = 한 줄" 이
#: 깨져 구분자를 쓴다. 이것도 바꾸면 `<br>` 든 표의 벡터가 무효가 된다
INTRACELL_SEP = " / "
_BR = re.compile(r"<br\s*/?>", re.I)


def strip_markup(fragment: str) -> str:
    """태그를 벗기고 엔티티를 푼다. **둘을 같이 한다** —
    태그만 벗기면 `&lt;작성 총괄&gt;` 이 그대로 남아 검색어와 안 맞는다(실물 발견).

    🔴 `<br>` 만은 **값 경계**다 (P0-6 ⑥a) — 조각으로 갈라 각각 벗기고 `INTRACELL_SEP` 로 잇는다.
    다른 인라인 태그(`<u>`·`<b>`)는 전처럼 빈 문자열로 벗긴다 — 공백으로 바꾸면 단어가 갈라진다.
    """
    parts = [_html.unescape(_TAG.sub("", p)).strip() for p in _BR.split(fragment or "")]
    return INTRACELL_SEP.join(p for p in parts if p)


def _layout(table_html: str) -> list[tuple[bool, list[str], int]]:
    """표를 **그리드로 펼친다** → `(헤더행인가, 보이는 셀 목록, 논리 열 수)`.

    🔴 **병합을 자리로 계산한다.** 앞 행에서 내려온 `rowspan` 이 칸을 차지하므로
    다음 셀의 열 위치가 밀린다 — 그걸 무시하고 세면 전파도 열 수도 틀린다.

    - `rowspan` 은 **값을 복제한다** — 아래 행이 자기가 무엇에 속하는지 알아야 한다
    - `colspan` 은 **자리만 차지한다** — 텍스트로 한 번만 나오는 게 맞다
    """
    out: list[tuple[bool, list[str], int]] = []
    carry: dict[int, tuple[str, int]] = {}      # 열 위치 → (값, 남은 행 수)
    for m in _ROW.finditer(table_html or ""):
        inner = m.group(1)
        found = _CELL.findall(inner)
        if not found and not carry:
            continue

        cells: list[str] = []
        col = 0
        for kind, attrs, body in found:
            while col in carry:                 # 내려온 병합이 이 칸을 차지한다
                cells.append(carry[col][0])
                col += 1
            text = strip_markup(body)
            cells.append(text)
            cs = int(m2.group(1)) if (m2 := _COLSPAN.search(attrs)) else 1
            if (m3 := _SPAN.search(attrs)) and int(m3.group(1)) > 1:
                for d in range(cs):
                    carry[col + d] = (text, int(m3.group(1)))
            col += cs
        while col in carry:                     # 행 끝에 남은 병합
            cells.append(carry[col][0])
            col += 1

        carry = {k: (t, n - 1) for k, (t, n) in carry.items() if n - 1 > 0}
        if cells:
            out.append((bool(re.search(r"<th[^>]*>", inner, re.I)), cells, col))
    return out


def parse_rows(table_html: str) -> list[tuple[bool, list[str]]]:
    """`(헤더행인가, [셀, 셀, ...])` 목록. **행·셀 경계를 여기서만 정한다.**"""
    return [(h, c) for h, c, _w in _layout(table_html)]


def logical_widths(table_html: str) -> list[int]:
    """행별 **논리 열 수**. 헤더와 값의 대응이 맞는지는 이 수로만 판정된다."""
    return [w for _h, _c, w in _layout(table_html)]


_CAPTION = re.compile(r"<caption[^>]*>(.*?)</caption>", re.I | re.S)


#: caption 표식 — 직렬화 첫 줄. 바꾸면 caption 있는 표의 벡터가 무효가 된다
CAPTION_PREFIX = "[caption] "


def table_caption(table_html: str) -> str:
    """`<caption>` 의 텍스트(태그 벗김). 없으면 빈 문자열.

    🔴 **이제 `serialize()` 가 첫 줄에 싣는다** (P0-6 ⑥b · `[2026-09-29]`) — kari 4/4 표의 제목·시점이
    검색 입력에서 통째로 빠져 있었다. caption 은 표 **자체의** 일부다(P0-5 의 주변 CAPTION element 와 다르다).
    옛 이름 `dropped_caption` 은 아래 별명으로 남긴다 — 이름이 뜻하던 "버려진다" 는 이제 거짓이다.

    ── 옛 docstring (C-6, 경위) ──

    🔴 **버린다는 사실이 어디에도 안 적혀 있었다** (C-6 · 실측 2026-09-22) —
    `_layout()` 은 `<tr>` 만 순회하므로 `<caption>` 을 **한 번도 보지 않는다.**
    Base·N·단위를 caption 에 넣어 두었더니 **모집단 정보가 청크 본문에 한 글자도 안 실렸고**,
    표 감사의 *"숫자 105→98"* 로 뒤늦게 드러났다.

    ▲ **여기서 고치지 않는다** — caption 을 본문으로 볼지 메타로 볼지는 **설계 선택**이고,
    지금 우회는 caption 을 표의 첫 헤더 행(`<tr><th colspan=N>`)으로 넣는 것이다.
    이 함수가 하는 일은 *"버려지는 것이 있다"* 를 **`loss` 가 셀 수 있게** 하는 것뿐이다.
    """
    m = _CAPTION.search(table_html or "")
    return strip_markup(m.group(1)).strip() if m else ""


dropped_caption = table_caption      # 호환 별명 — 새 코드는 `table_caption` 을 쓴다


def serialize_row(cells: list[str]) -> str:
    return CELL_SEP.join(cells)


class RaggedTable(ValueError):
    """행마다 칸 수가 다르다 — 헤더-값 대응이 어긋난 채 직렬화된다."""


def ragged_rows(table_html: str) -> list[tuple[int, int, int]]:
    """칸 수가 첫 행과 다른 행들 — `(행 번호, 칸 수, 첫 행 칸 수)`. 감사(`tables.py`)와 `strict` 가 쓴다."""
    rows = parse_rows(table_html)
    if not rows:
        return []
    width = len(rows[0][1])
    return [(i, len(cells), width) for i, (_, cells) in enumerate(rows) if len(cells) != width]


def serialize(table_html: str, *, strict: bool = False) -> str:
    """표 전체 → 텍스트. `block` 이 쓴다.

    행이 하나도 안 잡히면 **빈 문자열이 아니라 태그만 벗긴 원문**을 돌려준다 —
    표가 아닌 것이 들어왔을 수 있고, **조용히 버리지 않는다.**

    `strict=True` 면 **칸 수가 어긋난 행이 있을 때 선다**(`RaggedTable`) — 헤더와 값이 밀린 채 색인되는 것을
    막는다(이월 부채 "직렬화 fail-fast"). 기본은 off: 켜면 기존 색인 본문이 바뀔 수 있어 **recipe 축으로 올릴 일**이다.
    지금은 감사 러너가 `ragged_rows()` 로 센다.
    """
    rows = parse_rows(table_html)
    if not rows:
        return strip_markup(table_html)
    if strict and (bad := ragged_rows(table_html)):
        raise RaggedTable(f"칸 수 불일치 {len(bad)}행 — 예: 행 {bad[0][0]} 은 {bad[0][1]}칸, 첫 행은 {bad[0][2]}칸")
    cap = table_caption(table_html)          # ⑥b — 표 자체의 일부. 없으면 전과 바이트 동일
    lines = ([CAPTION_PREFIX + cap] if cap else []) + [serialize_row(cells) for _, cells in rows]
    return "\n".join(lines)


# ── 감사용 순수 함수 (P0-6 ③) — `runners/tables.py` 가 쓴다. 러너는 import 가 곧 실행이라 규칙은 여기 둔다
_NUM = re.compile(r"\d[\d,.]*")


def cell_numbers(table_html: str) -> list[str]:
    """**셀 본문**의 숫자만, 문서 순서대로. `<caption>`·속성(`width:33.3%`)의 숫자는 안 센다.

    🔴 `[2026-09-29 실측]` 전엔 감사가 태그를 공백으로 바꾼 **전체 HTML** 에서 세서 caption 의
    날짜가 분모에 들었고, kari 4표 중 2표가 "숫자 손실" 로 찍혔다 — 셀 값은 전부 살아 있었다.
    """
    out: list[str] = []
    for _kind, _attrs, body in _CELL.findall(table_html or ""):
        out += _NUM.findall(_TAG.sub(" ", body))
    return out


def caption_status(table_html: str, serialized: str) -> str:
    """`none`(caption 없음) · `dropped`(있는데 직렬화에 없다) · `kept`(직렬화에 실렸다)."""
    cap = dropped_caption(table_html)
    if not cap:
        return "none"
    return "kept" if (CAPTION_PREFIX + cap) in (serialized or "") else "dropped"

