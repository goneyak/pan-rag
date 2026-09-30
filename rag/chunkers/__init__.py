"""축 ②③④⑤ — 청킹. 축 ⑥(색인 적격성)은 여기 없다 (D-017)."""

from __future__ import annotations

import re

from rag.schema.chunk import Chunk

from rag.chunkers.base import ChunkerBase, estimate_tokens
from rag.chunkers.router import LaneRouter
from rag.chunkers.strategies import (BlockChunker, FlowChunker, RecordChunker,
                                     RecursiveChunker, WholeChunker)

def natural_key(s: str) -> tuple:
    """식별자를 **숫자로** 비교할 수 있게 쪼갠다 (`e2` < `e10`).

    🔴 **왜 필요한가** `[실측 2026-09-17]` — bbox 가 없는 포맷(md·DOCX·PPTX·HTML)에서는
    정렬 키의 앞 두 항(`page_start`·`top`)이 전부 동률이라 **꼬리 문자열이 순서를 정한다.**
    사전순이면 `e1 e10 e11 e12 e2 …` 가 되어 **문서 순서가 뒤집힌다.**

    그리고 이건 `refiners/base.py` 의 `_require_order()` 가 **못 잡는다** —
    order 는 0..N-1 로 유일하고 정렬돼 있으니 관문을 통과하고, `adjacent_merge` 가
    파편을 **사전순 다음** 청크에 붙인다. 조용히 틀린다.

    ▲ `flow` 는 `c{:04d}` 로 제로패딩이 있어 안 걸렸고, `block` 은 `e<n>` 이라 걸렸다.
    **패딩을 강제하지 않고 비교 쪽을 고친다** — `chunk_id` 는 캐시·근거 추적의
    식별자라 형식을 바꾸면 하류가 전부 따라 바뀐다.

    ▲ toy 코퍼스는 문서당 element 가 8개(한 자리)라 **사전순 = 숫자순**이어서
    끝까지 안 드러났다. 10개를 넘는 순간 드러난다.
    """
    return tuple((int(t), "") if t.isdigit() else (-1, t)
                 for t in re.split(r"(\d+)", s) if t != "")


def assign_document_order(chunks: list[Chunk]) -> list[Chunk]:
    """문서 안 순서를 확정한다 (D-022 ①).

    **전략은 자기 노드 밖을 모른다** — 노드 단위로 불리고, 레인별로 따로 돈다.
    그래서 전체 순서는 파이프라인이 정해야 한다. 여기를 안 부르면
    `document_order` 가 전부 0 이고, 그러면 `adjacent_merge` 가 **조용히 틀린다.**

    정렬 기준은 **결정적이어야 한다** — 같은 입력에 같은 순서가 나와야
    캐시와 회귀 비교가 성립한다.
    """
    def key(c: Chunk) -> tuple:
        top = min((r.top for r in c.span.regions), default=0.0)
        # page_start 가 None 인 포맷(HTML·대화)에서는 정수 순서가 없다.
        # `or 0` 으로 뭉개면 전부 맨 앞에 몰리지만 **결정적이긴 하다** —
        # 그 코퍼스의 진짜 순서는 external_ref 가 갖고, 정렬은 거기까지가 한계다.
        # 🔴 **뒤 두 항은 `natural_key` 를 거친다** — 앞 두 항이 동률일 때
        # 사전순이 순서를 정해버리면 `e10` 이 `e2` 앞에 온다 (natural_key 참조)
        return (c.span.page_start if c.span.page_start is not None else 0,
                top, natural_key(c.span.external_ref or ""), natural_key(c.chunk_id))

    return [c.model_copy(update={"document_order": i})
            for i, c in enumerate(sorted(chunks, key=key))]


__all__ = ["ChunkerBase", "LaneRouter", "estimate_tokens", "assign_document_order",
           "natural_key",
           "FlowChunker", "BlockChunker", "RecordChunker",
           "RecursiveChunker", "WholeChunker"]

# 층 5 조립 정본 — 러너가 `runpy` 로 우회하던 자리 (audit C1)
from rag.chunkers.build import (ChunkBuildResult,           # noqa: E402,F401
                                TABLE_CHUNKERS, build_chunks)
