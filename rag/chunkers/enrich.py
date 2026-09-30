"""축 ④ — 맥락 보강. 도표에 캡션·주석·상위 제목을 딸려 보낸다.

**왜 필요한가** — 도표를 떼어놓으면 의미가 없다. figure 의 추출 텍스트가
`1.9 2.0 2.2` 뿐인데 그대로 색인하면 무슨 숫자인지 알 수 없고 검색도 안 걸린다.
캡션 `<국내 성장률 전망>` 이 유일한 의미 단서인 경우가 많다 (figure-readout F-03).

붙이는 기준은 **bbox 근접도**다. ▲ 다단 레이아웃이라 **x 축도 봐야 한다** —
왼쪽 칼럼 그림에 오른쪽 칼럼 주석이 붙으면 안 된다.

🔴 **좌표가 없으면 읽기 순서로 잰다** (P0-5 · `[2026-09-29]`). `[실측 2026-09-17]` 근접 기준이 bbox
하나뿐이라 md·DOCX·PPTX·HTML 에서는 예외도 경고도 없이 캡션이 안 붙었고, 축 ④ 가 통째로 무효였다.
지금은 `resolve_context()` 가 가른다 — `region` 이 있으면 bbox(전과 동일), 없으면 **같은 표면(page_no)
안에서 `order_in_page` 거리 ≤ 1** 인 캡션·주석·제목을 붙이고 `context_scope="order"` 로 남긴다.
▲ pool 은 청커가 **같은 구조 노드(섹션)** 로 이미 좁혀 준다 — 순서 인접은 그 안에서만 뜻이 있다.
"""

from __future__ import annotations

from rag.schema.element import ElementType, NormalizedElement, Region

#: 도표에 붙일 수 있는 유형
ATTACHABLE = (ElementType.CAPTION, ElementType.FOOTNOTE, ElementType.HEADING)


def _x_overlap(a: Region, b: Region) -> float:
    """가로 겹침 비율. 다단에서 다른 칼럼을 배제하는 데 쓴다."""
    lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
    if hi <= lo:
        return 0.0
    return (hi - lo) / max(1.0, min(a.x1 - a.x0, b.x1 - b.x0))


def find_context(target: NormalizedElement, pool: list[NormalizedElement],
                 max_gap: float = 120.0, min_x_overlap: float = 0.5,
                 kinds: tuple[ElementType, ...] = ATTACHABLE) -> list[NormalizedElement]:
    """`target` 바로 위/아래에서 붙일 것을 찾는다.

    `max_gap` 단위는 **좌표계 단위**다 — Databricks 파서는 200DPI 픽셀이므로
    120px ≈ 43pt ≈ 한 줄 반. **파서가 바뀌면 이 값도 바뀐다** → 설정으로 뺀다.
    """
    if target.region is None:
        return []
    tb = target.region
    out = []
    for e in pool:
        if e is target or e.element_type not in kinds or e.region is None:
            continue
        # 🔴 같은 surface · 같은 **알려진** 좌표계만 잰다 (3f). 전엔 쪽 번호만 봤다 — 좌표계가 다르거나
        # 모르면(None) 간격·겹침 숫자는 뜻이 없다. R4·econ 은 frame 이 선언돼 있어 결과가 전과 같다
        if not tb.comparable_with(e.region):
            continue
        if _x_overlap(tb, e.region) < min_x_overlap:
            continue                      # 다른 칼럼이다
        gap_above = tb.top - e.region.bottom     # 위에 있는 것
        gap_below = e.region.top - tb.bottom     # 아래에 있는 것
        if 0 <= gap_above <= max_gap or 0 <= gap_below <= max_gap:
            out.append(e)
    # 읽기 순서대로
    return sorted(out, key=lambda x: (x.region.top, x.region.x0))


def compose(target_text: str, section_path: list[str],
            context: list[NormalizedElement]) -> str:
    """검색용 본문을 만든다. **원문(`content_raw`)과 따로 둔다** —

    제목 보강이 검색에 도움이 되는지는 재봐야 아는 실험 변수라
    보강본만 남기면 원본으로 되돌려 비교할 수 없다 (chunk.py 참조).
    """
    parts = []
    if section_path:
        parts.append(f"[{' > '.join(section_path)}]")
    for c in context:
        t = (c.text or "").strip()
        if t:
            parts.append(t)
    if target_text.strip():
        parts.append(target_text.strip())
    return "\n".join(parts)


def find_context_by_order(target: NormalizedElement, pool: list[NormalizedElement],
                          max_distance: int = 1,
                          kinds: tuple[ElementType, ...] = ATTACHABLE) -> list[NormalizedElement]:
    """좌표 없이 — **같은 표면**(`page_no`, 문서 그릇이면 `None` 끼리) 에서 읽기 순서가
    `max_distance` 안에 있는 것. 앞뒤 모두 본다. 읽기 순서로 정렬해 돌려준다."""
    out = [e for e in pool
           if e is not target and e.element_type in kinds
           and e.page_no == target.page_no
           and abs(e.order_in_page - target.order_in_page) <= max_distance]
    return sorted(out, key=lambda x: x.order_in_page)


def resolve_context(target: NormalizedElement, pool: list[NormalizedElement], *,
                    max_gap: float = 120.0, min_x_overlap: float = 0.5, order_distance: int = 1,
                    kinds: tuple[ElementType, ...] = ATTACHABLE) -> tuple[list[NormalizedElement], str]:
    """맥락을 찾고 **무엇으로 잰 건지**를 같이 돌려준다 — `(context, scope)`, scope ∈ {"bbox", "order"}.

    좌표가 있으면 bbox(전과 바이트 동일), 없으면 읽기 순서. 두 경로가 **같은 답을 내는지는 재보지 않았다** —
    좌표 있는 코퍼스에서 order 로도 재서 비교하는 것은 별 실험이다(FIELD-NOTES 후보).
    """
    if target.region is not None:
        return find_context(target, pool, max_gap=max_gap, min_x_overlap=min_x_overlap, kinds=kinds), "bbox"
    return find_context_by_order(target, pool, max_distance=order_distance, kinds=kinds), "order"

