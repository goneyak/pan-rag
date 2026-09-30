"""같은 recipe → 같은 부품 (부품직결 정리 · 2026-09-29).

구체 부품을 고르는 자리는 `runners/wiring.py` 하나다(composition root). 러너가 자기 손으로 `OllamaEmbedder(...)`·
`DenseExactRetriever(...)` 를 만들던 자리를 전부 wiring 으로 모았으니, **같은 spec 이면 같은 클래스·같은 체인**이
나와야 하고 spec 이 다르면 달라야 한다. 이게 깨지면 recipe 해시가 같은데 다른 부품이 돌아 비교가 무효가 된다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners"))

from rag.pipeline.spec import PipelineSpec                    # noqa: E402
from wiring import _dense, build_embedder, build_retriever, chain_of   # noqa: E402


class _C:
    def __init__(self, i):
        self.chunk_id = f"d::e{i}"; self.content = f"c{i}"; self.content_raw = f"c{i}"; self.metadata = {}


def _index():
    V = np.eye(3, dtype=np.float32)
    meta = [type("M", (), {"chunk_id": f"d::e{i}", "row_index": i})() for i in range(3)]
    return V, meta, {m.chunk_id: _C(i) for i, m in enumerate(meta)}


def _leaf(retr):
    node = retr
    while getattr(node, "base", None) is not None:
        node = node.base
    return node


def test_same_spec_same_embedder_class():
    a = build_embedder(PipelineSpec(embed_model="bge-m3"), resolve=False)
    b = build_embedder(PipelineSpec(embed_model="bge-m3"), resolve=False)
    assert type(a) is type(b) and a.model == b.model
    # 어댑터 선택 규칙은 wiring 하나 — 접두 `flag:` 와 `/` 가 다른 어댑터를 고른다(설치돼 있으면)
    assert type(a).__name__ == "OllamaEmbedder"


def test_same_spec_same_retriever_chain():
    V, meta, by_id = _index()
    s = PipelineSpec(retriever="dense")
    c1 = chain_of(build_retriever(s, V, meta, by_id, allow_unchecked=True))       # 단계 이름 목록(안쪽부터)
    c2 = chain_of(build_retriever(s, V, meta, by_id, allow_unchecked=True))
    assert c1 == c2
    assert chain_of(build_retriever(PipelineSpec(retriever="bm25"), V, meta, by_id, allow_unchecked=True)) != c1


def test_base_dense_is_the_chain_leaf():
    """진단이 참조선으로 쓰는 `build_dense` 의 안쪽(`_dense`)은 체인의 잎과 같은 클래스다 — 다른 검색기를 참조선으로 쓰면 진단이 무효다."""
    V, meta, by_id = _index()
    leaf = _leaf(build_retriever(PipelineSpec(retriever="dense", dedup="off"), V, meta, by_id, allow_unchecked=True))
    assert type(leaf) is type(_dense(V, meta, by_id))


# ── P-071 — 부품 생성자 기본값에 의존하지 않는다: spec 값이 그대로 부품에 도달한다 ──────────────
def test_pool_sizes_reach_the_components_from_spec():
    V, meta, by_id = _index()
    s = PipelineSpec(retriever="hybrid", dedup="exact", lane_filter="soft",
                     rrf_k=7, dedup_overfetch=5, lane_overfetch=9)
    r = build_retriever(s, V, meta, by_id, allow_unchecked=True)
    seen = {}
    node = r
    while node is not None:
        for attr in ("k", "overfetch"):
            if hasattr(node, attr):
                seen[(type(node).__name__, attr)] = getattr(node, attr)
        node = getattr(node, "base", None)
    assert seen[("DedupedRetriever", "overfetch")] == 5
    assert seen[("LaneFilteredRetriever", "overfetch")] == 9
    assert seen[("HybridRRFRetriever", "k")] == 7
