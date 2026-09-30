"""모델 둘을 같은 청크·같은 질문에 돌려 **무엇이 다른가**를 본다.

🔴 **리더보드가 아니다.** 30문항 골든셋도 아직 없고, 있어도 점수 순위를 매기는 용도가
아니다(`embedding-survey.md` 8절). 여기서 보는 것은 **case-level 차이**다 —

    A 만 상위에 올린 청크
    B 만 상위에 올린 청크
    둘 다 올린 청크

**둘 다 올린 것은 신호가 아니다.** 갈리는 자리가 신호다.

▲ **모델마다 차원이 다를 수 있다**(bge-m3 1024 · qwen3 최대 1024 설정 가능).
차원이 달라도 **각자의 공간 안에서 순위를 매기므로 비교는 성립한다** —
단 **점수 값 자체는 비교하면 안 된다.** 순위와 집합만 본다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document                            # noqa: E402
from chunk_probe import probe, recipe_chunk_args               # noqa: E402
# 🔴 청커 기준점은 `--recipe` 로 **명시** (P0-2 2e) — env 를 안 읽는다
ARGV, CHUNK = recipe_chunk_args(sys.argv)

from wiring import build_dense, build_embedder                # noqa: E402  구체 부품은 composition root 가 고른다
from rag.pipeline.spec import PipelineSpec                    # noqa: E402
from rag.context.citation import format_location                    # noqa: E402  위치 표시는 렌더러 한 곳 (P-064 ⑦)

MODELS = ARGV[1].split(",") if len(ARGV) > 1 else ["bge-m3", "qwen3-embedding:0.6b"]
TOP_K = int(ARGV[2]) if len(ARGV) > 2 else 5
QUERIES = [
    "2026년 소비자물가 전망은?",
    "반도체 수출 증가율은 얼마인가",
    "건설투자는 어떻게 전망되나",
    "미국 관세 정책의 영향",
    "GDP 성장률 전망치의 중윗값",     # 🔴 오독(`증웠없`)이 걸린 자리
]
CONFIG = {"input_source": "content", "document_prefix": "", "query_prefix": "",
          "metric": "cosine", "batch_size": 16}

# ── 청크는 한 번만 만든다 — 모델만 바꾼다 ───────────────────────────────
# 🔴 판본 이름을 박지 않는다 (P-023) · `runpy` 제거 `[09-21 audit C1]`
chunks = probe(default_document(), chunk_args=CHUNK)[0].chunks
by_id = {c.chunk_id: c for c in chunks}
print(f"■ 모델 비교 — 청크 {len(chunks)}개 고정 · 모델만 바꾼다\n")

# ── 모델별로 색인하고 검색한다 ──────────────────────────────────────────
results: dict[str, dict[str, list]] = {}
for model in MODELS:
    # 모델 이름 → 어댑터 는 wiring 규칙(`flag:`·`/`·그 외) 하나다. 여기서 Ollama 를 박으면 HF·Flag 모델을 못 비교한다
    emb = build_embedder(PipelineSpec(embed_model=model))
    meta, vecs = emb.embed(chunks, CONFIG)
    V = np.asarray(vecs, dtype=np.float32)
    print(f"  {model:<24} dim {V.shape[1]:>4} · precision {emb._precision} "
          f"· norm {np.linalg.norm(V, axis=1).mean():.4f}")
    r = build_dense(V, meta, by_id, embedder=emb, search_config=CONFIG)
    per_q = {}
    for q in QUERIES:
        qv = emb.embed_query(q, CONFIG)
        res = r.search(qv, TOP_K, {**CONFIG, "query_text": q})
        per_q[q] = [h.chunk_id for h in res.hits]
    results[model] = per_q

# ── 비교 — **갈리는 자리만 본다** ───────────────────────────────────────
a, b = MODELS[0], MODELS[1]
print(f"\n{'='*78}")
for q in QUERIES:
    sa, sb = results[a][q], results[b][q]
    only_a = [c for c in sa if c not in sb]
    only_b = [c for c in sb if c not in sa]
    both = [c for c in sa if c in sb]
    print(f"\n■ {q}")
    print(f"  둘 다 상위 {len(both)}/{TOP_K} · {a} 만 {len(only_a)} · {b} 만 {len(only_b)}")
    for label, ids in ((f"  ── {a} 만 ──", only_a), (f"  ── {b} 만 ──", only_b)):
        if not ids:
            continue
        print(label)
        for cid in ids:
            c = by_id.get(cid)
            path = " > ".join(c.section_path) if c and c.section_path else "(섹션 없음)"
            rank_a = sa.index(cid) + 1 if cid in sa else "-"
            rank_b = sb.index(cid) + 1 if cid in sb else "-"
            where = format_location(c.span.unit, c.span.page_start, c.span.page_end, c.span.external_ref, show_range=True) if c else "?"
            print(f"     [{c.lane.value if c else '?'}] {where} "
                  f"{path}  (rank {a}={rank_a} · {b}={rank_b})")
            print(f"        {(c.content[:88] if c else '')!r}")

print(f"\n{'='*78}")
print("  ▲ **점수 값은 비교하지 않았다** — 공간이 다르면 스케일도 다르다. 순위와 집합만 본다")
print("  ▲ **어느 쪽이 낫다는 판정이 아니다** — 골든셋이 붙어야 정답을 안다")
