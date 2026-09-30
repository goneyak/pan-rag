"""전략 비교 연기 실행 — 같은 실물에 청커를 바꿔 먹이고 **분포만** 본다.

**측정이 아니다.** 어느 전략이 좋은지는 검색으로 재야 하고, 여기서 보는 것은
*계약이 실물을 담는가* · *분포가 말이 되는가* 뿐이다 (`chunk_probe.py` 와 같은 태도).
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document                            # noqa: E402
from chunk_probe import probe, recipe_chunk_args               # noqa: E402

from rag.chunkers import (BlockChunker, FlowChunker, LaneRouter,      # noqa: E402
                          RecordChunker, RecursiveChunker, WholeChunker)
from rag.schema.element import Lane                                   # noqa: E402

# 🔴 **판본 이름을 박지 않는다** (P-023) — 없으면 코퍼스의 **첫 문서**다.
# 앞 판은 `"2026-08"` 이었고, 그건 **앞 코퍼스의 판본**이라 새 코퍼스에서는
# 없는 문서를 조용히 찾다가 빈 결과를 냈다
# 🔴 청커 기준점은 `--recipe` 로 **명시** (P0-2 2e) — env 를 안 읽는다
ARGV, CHUNK = recipe_chunk_args(sys.argv)
DOC = ARGV[1] if len(ARGV) > 1 else default_document()
# 🔴 **여기만 `chunks` 가 아니라 셋을 꺼내갔다** `[09-21 전수 확인]` —
# `list[Chunk]` 만 돌려주는 계약이었다면 이 한 곳이 우회로 남는다
_res = probe(DOC, chunk_args=CHUNK)[0]
struct, by_id, router = _res.structure, _res.by_id, _res.router


def run(chunker, lane: Lane, cfg: dict) -> list:
    out = []
    for node in struct.nodes:
        mine = [by_id[i] for i in node.element_ids if i in by_id]
        if not mine:
            continue
        lanes = router.split(mine)
        els = lanes.get(lane, [])
        if not els:
            continue
        path = [node.title] if node.title else []
        out += chunker.chunk(els, struct, node, {**cfg, "section_path": path,
                                                 "context_pool": mine})
    return out


def line(name: str, cs: list) -> None:
    if not cs:
        print(f"  {name:<12} 0건")
        return
    tk = sorted(c.token_count for c in cs)
    frag = sum(1 for c in cs if c.token_count < 32)
    print(f"  {name:<12} {len(cs):>4}청크  "
          f"min {tk[0]:>4} · p50 {statistics.median(tk):>6.0f} · p90 {tk[int(len(tk)*.9)-1]:>5} · max {tk[-1]:>5}  "
          f"· 32미만 {frag:>3}  · id중복 {len(cs)-len({c.chunk_id for c in cs})}")


print(f"■ {DOC} · 같은 요소·같은 뼈대에 전략만 바꾼다\n")
print("[prose 레인]")
line("flow", run(FlowChunker(), Lane.PROSE,
                 {"target_tokens": 512, "min_tokens": 32, "no_atom_split": True}))
line("recursive", run(RecursiveChunker(), Lane.PROSE,
                      {"target_tokens": 512, "min_tokens": 32}))
line("whole", run(WholeChunker(), Lane.PROSE, {}))

print("\n[table 레인]")
line("block", run(BlockChunker(), Lane.TABLE, {"max_chars": 3000}))
line("record", run(RecordChunker(), Lane.TABLE, {"repeat_header": True}))

rec = run(RecordChunker(), Lane.TABLE, {"repeat_header": True})
if rec:
    print("\n  ── record 표본 (헤더가 행마다 붙는지) ──")
    for c in rec[:3]:
        print(f"  {c.chunk_id[-16:]:<18} {c.content[:72]!r}")
