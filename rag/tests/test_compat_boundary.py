"""호환성 경계 — **검사 안 된 조합은 검색이 안 돈다** (check_compatible 강제 · 2026-09-29).

세 가지를 고정한다.
  · incompatible → 안쪽 `search()` 0회, `IncompatibleArtifact`
  · compatible   → 정상 실행, 검사는 체인 전체에 **한 번**, 결과 진단에 `compatibility_checked=True`
  · 러너가 `check_compatible` 을 직접 부르지 않아도 같은 보호 — 실제로 부르는 곳이 경계 둘뿐임을 AST 로 고정
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners"))

from rag.pipeline.spec import PipelineSpec                                  # noqa: E402
from rag.retrievers import CompatibilityGuard, IncompatibleArtifact, RetrieverBase   # noqa: E402
from rag.schema.embedding import EmbeddingResult                            # noqa: E402
from rag.schema.retrieval import RetrievalResult                            # noqa: E402
from wiring import build_retriever, chain_of, guard                        # noqa: E402


class _Counting(RetrieverBase):
    retriever_id = "dense_exact"
    def __init__(self):
        self.calls = 0
    def search(self, q, top_k, config):
        self.calls += 1
        return RetrievalResult(query_id="q", experiment_id="e", query_text="t", retriever_id=self.retriever_id,
                               metric="dot", hits=[], diagnostics=dict(config.get("diagnostics") or {}))


def _meta(n=3, **kw):
    base = dict(model_id="bge-m3", model_digest="d1", precision="F16", dimension=3, embedder_id="ollama",
                input_source="content", document_prefix="", normalized=True)
    base.update(kw)
    return [EmbeddingResult(chunk_id=f"d::e{i}", vector_ref=str(i), input_hash=f"h{i}", cache_key=f"k{i}", **base)
            for i in range(n)]


def _qmeta(**kw):
    m = dict(model_digest="d1", precision="F16", dimension=3, embedder_id="ollama")
    m.update(kw)
    return lambda dim: {**m, "dimension": dim}


def test_incompatible_never_reaches_inner_search():
    inner = _Counting()
    g = CompatibilityGuard(inner, _meta(), _qmeta(model_digest="OTHER"))
    with pytest.raises(IncompatibleArtifact):
        g.search([1.0, 0.0, 0.0], 3, {})
    assert inner.calls == 0                      # 부분 결과 없음


def test_compatible_runs_and_checks_exactly_once():
    inner = _Counting()
    g = CompatibilityGuard(inner, _meta(), _qmeta())
    for _ in range(3):
        res = g.search([1.0, 0.0, 0.0], 3, {})
        assert res.diagnostics["compatibility_checked"] is True
    assert inner.calls == 3 and g.checked


def test_dimension_mismatch_is_caught_from_the_query_vector():
    inner = _Counting()
    g = CompatibilityGuard(inner, _meta(dimension=1024), _qmeta())
    with pytest.raises(IncompatibleArtifact):
        g.search([1.0, 0.0, 0.0], 3, {})         # 질의 3차원 ≠ 문서 1024
    assert inner.calls == 0


class _Emb:
    embedder_id = "ollama"; model = "bge-m3"; _digest = "d1"; _precision = "F16"


def test_build_retriever_wraps_the_whole_chain_once():
    """중첩 체인(dedup 등)도 바깥 경계 하나 — `chain_of` 는 경계를 벗기고 본다."""
    V = np.eye(3, dtype=np.float32); meta = _meta()
    class _C:  # noqa: E306
        def __init__(self, i): self.chunk_id = f"d::e{i}"; self.content = f"c{i}"; self.content_raw = f"c{i}"; self.metadata = {}
    by_id = {m.chunk_id: _C(i) for i, m in enumerate(meta)}
    retr = build_retriever(PipelineSpec(retriever="dense"), V, meta, by_id, embedder=_Emb(), search_config={})
    assert isinstance(retr, CompatibilityGuard)
    assert not isinstance(retr.guarded, CompatibilityGuard)
    assert chain_of(retr) == chain_of(retr.guarded)   # 선언 대조는 경계와 무관
    assert not retr.checked                             # 검사는 첫 질의에서 — 만들 때는 아직


def test_build_retriever_refuses_without_embedder():
    V = np.eye(3, dtype=np.float32); meta = _meta()
    with pytest.raises(ValueError, match="임베더"):
        build_retriever(PipelineSpec(retriever="dense"), V, meta, {m.chunk_id: None for m in meta})


# ── 구조 테스트 — 정책이 러너로 다시 새지 않는다 ─────────────────────────────────────
BOUNDARY = {"rag/retrievers/base.py", "rag/retrievers/guard.py"}


def _py_files():
    for d in ("rag", "runners"):
        for p in (ROOT / d).rglob("*.py"):
            if "tests" in p.parts or "__pycache__" in p.parts:
                continue
            yield p


def test_check_compatible_is_called_only_at_the_boundary():
    """`check_compatible` 이름을 코드(주석 제외)에서 쓰는 파일은 경계 둘뿐이다."""
    offenders = []
    for p in _py_files():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
                {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if "check_compatible" in names and str(p.relative_to(ROOT)) not in BOUNDARY:
            offenders.append(str(p.relative_to(ROOT)))
    assert offenders == [], offenders


def test_allow_unchecked_is_test_only():
    """`allow_unchecked=True` 는 우회 경로다 — 테스트 밖에서 쓰면 이 테스트가 깨진다."""
    offenders = []
    for p in _py_files():
        if p.name == "wiring.py":
            continue                              # 정의 자리
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.keyword) and n.arg == "allow_unchecked":
                offenders.append(str(p.relative_to(ROOT)))
    assert offenders == [], offenders


# ── F01 · 질의 표현마다 대조할 것이 다르다 (2026-09-29) ──────────────────────────────
# 전엔 늘 dense 로 대조해서 `bm25`·`sparse_vec` 단독(질의 벡터 `[]`)이 `문서 3 ≠ 질의 0` 으로 섰다.
# R4 recipe 가 dense 라 840 테스트가 이 경로를 한 번도 안 지났다 — 외부 리뷰가 재현했다.

def _by_id(meta):
    class _C:  # noqa: E306
        def __init__(self, i): self.chunk_id = f"d::e{i}"; self.content = f"매출 {i}"; self.content_raw = self.content; self.metadata = {}; self.span = None; self.facets = {}
    return {m.chunk_id: _C(i) for i, m in enumerate(meta)}


def test_bm25_alone_runs_without_embedder_and_says_lexical():
    V = np.eye(3, dtype=np.float32); meta = _meta()
    retr = build_retriever(PipelineSpec(retriever="bm25"), V, meta, _by_id(meta), search_config={})
    assert isinstance(retr, CompatibilityGuard) and retr.query_space == "lexical"
    res = retr.search([], 3, {"query_text": "매출"})          # 🔴 전엔 여기서 IncompatibleArtifact
    assert res.diagnostics["compatibility_checked"] is False       # 검사한 척 하지 않는다
    assert res.diagnostics["compatibility_space"] == "lexical"
    assert "dimension" in res.diagnostics["compatibility_not_applicable"]


def test_sparse_query_skips_only_dimension():
    inner = _Counting()
    g = CompatibilityGuard(inner, _meta(), _qmeta(), query_space="sparse")
    res = g.search([], 3, {})                                  # 질의 dense 벡터 없음
    assert res.diagnostics["compatibility_not_applicable"] == ["dimension"]
    assert "dimension" not in res.diagnostics["compatibility_unchecked"]   # "모른다" 와 섞지 않는다


def test_sparse_query_still_catches_a_different_model():
    inner = _Counting()
    g = CompatibilityGuard(inner, _meta(), _qmeta(model_digest="OTHER"), query_space="sparse")
    with pytest.raises(IncompatibleArtifact):
        g.search([], 3, {})
    assert inner.calls == 0


def test_dense_still_refuses_an_empty_query_vector():
    # dense 질의에서 빈 벡터는 여전히 사고다 — 공간 판정을 느슨하게 만든 게 아니다
    g = CompatibilityGuard(_Counting(), _meta(), _qmeta())
    with pytest.raises(IncompatibleArtifact):
        g.search([], 3, {})


# ── R02 · sparse 를 연결 안 한 명령은 artifact 오류 전에 "지원 안 함" 으로 선다 (2026-09-30) ──
@pytest.mark.parametrize("retriever", ["sparse_vec", "hybrid_sparse"])
@pytest.mark.parametrize("runner", ["query", "answer", "diag", "pipecheck"])
def test_unwired_runner_refuses_sparse_with_a_support_message(retriever, runner):
    from wiring import require_sparse_support
    with pytest.raises(SystemExit, match="지원하지 않는다"):
        require_sparse_support(PipelineSpec(retriever=retriever), runner)


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
def test_non_sparse_retrievers_pass_everywhere(retriever):
    from wiring import require_sparse_support
    require_sparse_support(PipelineSpec(retriever=retriever), "query")      # 서지 않는다
    require_sparse_support(PipelineSpec(retriever="sparse_vec"), "eval")    # eval 은 연결돼 있다
