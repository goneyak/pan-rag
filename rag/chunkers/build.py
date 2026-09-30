"""청킹 **조립**. 요소와 구조를 받아 청크를 만든다 — 이게 정본이다.

🔴 **왜 생겼나 — `[09-21 audit C1]`.** 이 조립이 `runners/chunk_probe.py` **모듈 본문**에
있었다. 모듈 본문이라 **import 하면 실행된다.** 그래서 이 계산이 필요한 러너 일곱은
전부 이렇게 우회했다.

    sys.argv = ["chunk_probe.py", DOC]          # 위치 인자를 흉내내고
    with redirect_stdout(io.StringIO()):        # 출력이 리포트를 덮으니 삼키고
        ns = runpy.run_path(..., run_name="__probe__")
    chunks = ns["chunks"]                       # 전역 네임스페이스에서 꺼낸다

**CLI 가 라이브러리 자리에 있었던 것**이고, `runpy` 7건은 그 증상이었다.

## 이 모듈이 모르는 것

- **코퍼스 레이아웃** — 요소와 outline 을 **받는다.** `corpus/` 를 열지 않는다
- **환경변수** — `RAGKIT_*` 를 읽지 않는다. 해석은 CLI 어댑터가 하고 여기는 **값을 받는다**
- **출력** — `print` 하지 않는다. 그리는 것은 `chunk_probe.py` 가 한다

⇒ 기본값도 없다. `table_chunker`·`repeat_header` 는 **반드시 넘긴다.**
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from rag.chunkers import (BlockChunker, FlowChunker, LaneRouter,
                          assign_document_order)
from rag.chunkers.strategies.record import RecordChunker
from rag.schema.element import Lane
from rag.structure import StructureResolver, assign_elements

#: 표 lane 의 청킹 축. `both` = multi-scale(표 전체 + 행 단위 둘 다 색인)
TABLE_CHUNKERS = ("block", "record", "both")

#: **레인은 router 가 정하고 파이프라인이 전달한다** — 전략이 박지 않는다 (D-017)
LANE_RULES = [
    {"element_type": "table",  "lane": "table"},
    {"element_type": "figure", "lane": "figure"},
    {"element_type": ["paragraph", "heading", "footnote", "caption"], "lane": "prose"},
]


@dataclass(frozen=True)
class ChunkBuildResult:
    """부르는 쪽이 **실제로 쓰는 것만** 담는다 `[09-21 전수 확인]`.

    `runpy` 로 꺼내가던 전역이 넷이었다 — `chunks`(6곳) · `struct`·`by_id`·`router`
    (`strategy_probe` 1곳). 그래서 `list[Chunk]` 만 돌려주면 **한 곳이 우회로 남는다.**
    """

    chunks: list
    structure: Any
    by_id: dict
    router: LaneRouter
    #: 구조 매칭 관측 — 리포트가 그린다. 판정이 아니라 사실이다
    resolve_report: Any


def build_chunks(elements: Sequence, outline: Any, *,
                 table_chunker: str, repeat_header: bool,
                 structure_threshold: float, prose_target_tokens: int, prose_min_tokens: int,
                 block_max_chars: int, record_min_cells: int) -> ChunkBuildResult:
    """요소 + outline → 청크. **읽지도 그리지도 않는다.**

    🔴 **청커 값에 기본값이 없다** (P0-2 2e) — 전엔 `0.8 · 512 · 32 · 3000 · 2` 가 이 함수 안에
    숫자로 박혀 있어 recipe 어디에도 안 남았다. 이제 전부 받는다(`ResolvedRecipe.chunk_args()`).
    값을 **바꾸는 재설계는 하지 않았다** — 레인 규칙·전략 분류는 P0-3·P0-6.

    🔴 순서가 계약이다 — `assign_document_order` 를 안 부르면 전부 0 이고,
    순서 의존 정제가 실행 전에 FAIL 한다 (D-022 ①).
    """
    if table_chunker not in TABLE_CHUNKERS:
        raise ValueError(f"table_chunker 는 {'|'.join(TABLE_CHUNKERS)} 다 — {table_chunker}")

    structure, report = StructureResolver(threshold=structure_threshold).resolve(outline, elements)
    structure = assign_elements(structure, elements)
    router = LaneRouter(rules=LANE_RULES, default_lane="prose")

    flow, block, record = FlowChunker(), BlockChunker(), RecordChunker()
    by_id = {e.element_id: e for e in elements}
    chunks: list = []
    for node in structure.nodes:
        mine = [by_id[i] for i in node.element_ids if i in by_id]
        if not mine:
            continue
        lanes = router.split(mine)
        path = [node.title] if node.title else []
        chunks += flow.chunk(lanes.get(Lane.PROSE, []), structure, node,
                             {"target_tokens": prose_target_tokens, "min_tokens": prose_min_tokens,
                              "section_path": path, "lane": Lane.PROSE.value})
        for lane in (Lane.TABLE, Lane.FIGURE):
            # 표 lane 만 축이 열려 있다. figure 는 `block` 고정 — **한 번에 한 레버**
            els_here = lanes.get(lane, [])
            base = {"section_path": path, "context_pool": mine, "lane": lane.value}
            is_table = lane is Lane.TABLE
            want_block = (not is_table) or table_chunker in ("block", "both")
            want_record = is_table and table_chunker in ("record", "both")
            if want_block:
                chunks += block.chunk(els_here, structure, node,
                                      {**base, "max_chars": block_max_chars})
            if want_record:
                chunks += record.chunk(els_here, structure, node,
                                       {**base, "repeat_header": repeat_header,
                                        "min_cells": record_min_cells})

    # **파이프라인이 문서 안 순서를 확정한다** (D-022 ①) — 전략은 자기 노드 밖을 모른다
    chunks = assign_document_order(chunks)
    return ChunkBuildResult(chunks=chunks, structure=structure, by_id=by_id,
                            router=router, resolve_report=report)
