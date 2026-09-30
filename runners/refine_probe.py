"""정제 QA — 실물 청크에 refiner 를 먹이고 **오염 없이 줄었는지**를 잰다 (D-020).

**성공 기준이 "파편이 줄었다" 가 아니다.** 줄이는 건 쉽고, 잘못 붙이면서 줄이는 건 더 쉽다.
게이트는 **오병합 0 · 도표 무손상 · 근거 추적 100%** 다.

`chunk_probe.py` 를 그대로 돌려 청크를 얻는다 — 청킹 경로를 복제하면 정본이 둘이 된다.
"""
from __future__ import annotations

import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document                            # noqa: E402
from chunk_probe import probe, recipe_chunk_args               # noqa: E402

from rag.refiners import AdjacentMergeRefiner          # noqa: E402
from rag.schema.element import Lane                    # noqa: E402

# 🔴 **판본 이름을 박지 않는다** (P-023) — 없으면 코퍼스의 **첫 문서**다.
# 앞 판은 `"2026-08"` 이었고, 그건 **앞 코퍼스의 판본**이라 새 코퍼스에서는
# 없는 문서를 조용히 찾다가 빈 결과를 냈다
# 🔴 청커 기준점은 `--recipe` 로 **명시** (P0-2 2e) — env 를 안 읽는다
ARGV, CHUNK = recipe_chunk_args(sys.argv)
DOC = ARGV[1] if len(ARGV) > 1 else default_document()
FLOOR = int(ARGV[2]) if len(ARGV) > 2 else 32

# 🔴 `runpy` + 출력 삼키기를 걷어냈다 `[09-21 audit C1]` — 이제 아무것도 안 찍힌다
before = probe(DOC, chunk_args=CHUNK)[0].chunks

after = AdjacentMergeRefiner().refine(before, {"min_tokens": FLOOR, "lanes": ["prose"]})

# ── 지표 ────────────────────────────────────────────────────────────────
def frags(cs):
    return [c for c in cs if c.lane == Lane.PROSE and c.token_count < FLOOR]

merged = [c for c in after
          if any(r["refiner_id"] == "adjacent_merge" for r in c.metadata.get("refiners", []))]

# 오병합 — 합친 원본의 section_path 가 달랐던 경우. 규칙이 막고 있으므로 0 이어야 한다
by_id = {c.chunk_id: c for c in before}
wrong_section = 0
for c in merged:
    for r in c.metadata["refiners"]:
        src = by_id.get(r.get("merged_chunk_id"))
        if src is not None and src.section_path != by_id[c.chunk_id].section_path:
            wrong_section += 1

# 도표 무손상 — table/figure 청크가 하나라도 바뀌었나
blocks_before = {c.chunk_id: c.content for c in before if c.lane in (Lane.TABLE, Lane.FIGURE)}
blocks_after = {c.chunk_id: c.content for c in after if c.lane in (Lane.TABLE, Lane.FIGURE)}
blocks_touched = sum(1 for k, v in blocks_after.items() if blocks_before.get(k) != v)

# 근거 추적 — 원본 element_id 가 하나도 사라지지 않았나
els_before = {e for c in before for e in c.lineage.element_ids}
els_after = {e for c in after for e in c.lineage.element_ids}
lost_elements = els_before - els_after

# 사라진 chunk_id 가 metadata 로 추적되나
ids_before, ids_after = {c.chunk_id for c in before}, {c.chunk_id for c in after}
traced = {r.get("merged_chunk_id") for c in merged for r in c.metadata["refiners"]}
untraced = (ids_before - ids_after) - traced

print(f"■ {DOC} · adjacent_merge(min_tokens={FLOOR}, lanes=[prose])\n")
print(f"  청크          {len(before)} → {len(after)}")
print(f"  prose 파편    {len(frags(before))} → {len(frags(after))}")
print(f"  병합된 청크   {len(merged)}")
print()
print("  ── 게이트 (전부 0 이어야 한다) ──")
print(f"  오병합(섹션 다름)     {wrong_section}")
print(f"  도표 훼손             {blocks_touched}")
print(f"  사라진 element        {len(lost_elements)}")
print(f"  추적 안 되는 chunk_id {len(untraced)}")

if frags(after):
    print("\n  ── 남은 파편 (붙일 이웃이 없었다) ──")
    for c in frags(after):
        print(f"  [{c.token_count:>3}tok] path={c.section_path} {c.content[:40]!r}")
if merged:
    print("\n  ── 병합 표본 ──")
    for c in merged[:3]:
        r = c.metadata["refiners"][0]
        print(f"  +{r['merged_tokens']:>3}tok → {c.chunk_id[-12:]:<14} {c.content[:52]!r}")
