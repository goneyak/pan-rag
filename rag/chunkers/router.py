"""element → lane 배정. **규칙이 코드가 아니라 설정에 있다.**

PPTX 가 들어오면 `{element_type: slide, lane: slide}` 한 줄이 늘 뿐 코드는 안 바뀐다.

▲ 지금은 `element_type` 만 본다. 장기적으로는 속성 조건(`char_count_gt` 같은)과
`node_type` 도 봐야 하지만 **쓸 데가 생길 때 넓힌다** (D-017).
"""

from __future__ import annotations

from typing import Any

from rag.schema.element import ElementType, Lane, NormalizedElement


class LaneRouter:
    """규칙 목록을 위에서부터 맞춰 본다. 안 맞으면 `default_lane`."""

    def __init__(self, rules: list[dict[str, Any]], default_lane: str = "prose") -> None:
        self.rules = rules
        self.default_lane = Lane(default_lane)

    def lane_of(self, e: NormalizedElement) -> Lane:
        for r in self.rules:
            want = r.get("element_type")
            types = want if isinstance(want, list) else [want]
            if e.element_type.value in types:
                return Lane(r["lane"])
        return self.default_lane

    def split(self, elements: list[NormalizedElement]) -> dict[Lane, list[NormalizedElement]]:
        """레인별로 가른다. **순서는 보존한다** — 읽기 순서가 청킹에 의미를 갖는다."""
        out: dict[Lane, list[NormalizedElement]] = {}
        for e in elements:
            out.setdefault(self.lane_of(e), []).append(e)
        return out
