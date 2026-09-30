"""인용 위치 표시 — **위치를 사람에게 보이는 곳은 여기 한 곳이다** (P-064 ⑦ · P0-3 3d).

전에는 표시하는 쪽마다 `f"p.{page_start}"` 를 직접 찍었다(`context/builder.py` · `runners/tables.py` ·
`runners/fail_diag.py`). 그래서 쪽이 없는 HTML 도 `p.1`·`p.?`·`pNone` 으로 보였다 — 표시하는 쪽이
**unit 을 안 보고** 숫자만 봤기 때문이다. 하류는 `page_start` 를 직접 해석하지 않고 이 함수를 부른다.

규칙은 unit 별이다. 모르는 unit 은 `"{unit} {값}"` 으로 떨어지되 **지어내지 않는다.**
위치가 없으면 `"위치 미상"` — 쪽 1 도 `p.?` 도 아니다(`p.` 는 이미 "쪽" 이라고 주장한다).

🔴 **`page` 는 시작 쪽만 보인다** (`p.7`, 범위 `p.7-8` 이 아니다). 3d 전 표시가 그랬고, 이걸 바꾸면
PDF 경로의 컨텍스트 문자열이 바뀐다 — PDF 는 migration 내내 바이트 동일이 계약이다(P-064 ⑨).
범위 표시는 사용자 표시 설계 문제로 따로 정한다.
"""
from __future__ import annotations

from rag.schema.chunk import Span
from rag.schema.locator import Locator

UNKNOWN = "위치 미상"
# DOM 경로·여러 ref 를 이은 문자열은 수백 자가 될 수 있다 — 표시는 줄이되 **정본(ref)은 안 줄인다**
MAX_REF = 40


def _short(ref: str) -> str:
    # 첫 ref 만 보인다(`span_of` 가 `|` 로 잇는다). 나머지가 있으면 있다는 표시만 남긴다
    first, more = ref.split("|", 1)[0], "|" in ref
    s = first if len(first) <= MAX_REF else first[:MAX_REF - 1] + "…"
    return s + (" 외" if more else "")


def format_location(unit: str | None, start: int | None, end: int | None = None,
                    ref: str | None = None, *, show_range: bool = False) -> str:
    """위치 한 줄. 세 입력 모양(Span · Locator · 골든 SourceLocator)이 모두 여기로 온다.

    `show_range=False`(기본) 는 **시작만** 보인다 — 생성 컨텍스트가 이 모양이고, 바꾸면 PDF 컨텍스트
    문자열이 바뀐다(R4 다중 쪽 청크 2/101 실측). **진단 러너**(query·chunk_probe·model_compare)만
    `show_range=True` 로 `p.6-7` 을 본다 — 사람이 범위를 알아야 하는 자리다.
    """
    ref = (ref or "").strip() or None
    if start is None and ref is None:
        return UNKNOWN
    span = f"{start}-{end}" if (show_range and start is not None and end is not None and end != start) else start
    if unit == "page":
        # 쪽 단위인데 순번이 없고 ref 만 있으면 ref 를 보인다 — 쪽 번호를 지어내지 않는다
        return f"p.{span}" if start is not None else _short(ref)
    if unit == "slide":
        return f"slide {span}" if start is not None else f"slide {_short(ref)}"
    if unit == "sheet":
        # 시트는 이름(ref)이 사람이 아는 위치다. 순번은 이름이 없을 때만
        return f"sheet {_short(ref)}" if ref else f"sheet {start}"
    # 그 밖의 unit(dom·block·turn …) — 단위를 밝히고 값을 그대로. 사람용 이름(제목)으로
    # 바꾸는 것은 표시 설계의 일이고 여기서 추측하지 않는다
    return f"{unit} {span}" if start is not None else f"{unit} {_short(ref)}"


def render_span(span: Span | None) -> str:
    """청크 범위 → 표시. `None` = 청크 본문을 못 찾아 위치를 모르는 근거."""
    if span is None:
        return UNKNOWN
    return format_location(span.unit, span.page_start, span.page_end, span.external_ref)


def render_locator(loc: Locator | None) -> str:
    """점 위치 → 표시. `None` = 파서가 위치를 안 줬다(Databricks 쪽 모름 등)."""
    if loc is None:
        return UNKNOWN
    return format_location(loc.unit, loc.index, None, loc.ref)


__all__ = ["UNKNOWN", "format_location", "render_locator", "render_span"]
