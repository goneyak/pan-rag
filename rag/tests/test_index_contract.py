"""층 8 **색인 계약** (audit C3).

🔴 **`parts` §8 이 `✗ index 0 · ● retriever 2` 라고 말하고 있었다** — 검색기는 있는데
색인이 없어서 러너마다 `embeddings.npy` 를 직접 열었다(5파일 22건).

**이 파일이 지키는 것 셋**
  ① 계약이 작다 — `plan`·`build`·`search` 뿐. deployment 요구사항을 미리 넣지 않는다
  ② **`excluded` 는 `build` 가 소유한다** — 검색이 아니라 색인의 처분이다
  ③ 검색 결과가 기존 numpy 경로와 **정확히 같다** (감싸서 구조로 보장)
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from rag import registry
from rag.indexes import IndexBase, IndexBuildResult, IndexExclusion, MemoryDenseIndex
from rag.retrievers import DenseExactRetriever
from rag.schema.chunk import Span

ROOT = Path(__file__).resolve().parents[2]

#: 🔴 **이번에 넣지 않기로 한 것.** 생기면 이 테스트가 터지고, 그때 *왜* 를 적는다.
#: ▲ `version`(어댑터 판)은 여기 없다 — 그건 **정체성 속성**이지 색인 버전 API 가 아니다.
#: 넣지 않기로 한 것은 `index_version`·`alias` 쪽이다
DEFERRED = ("upsert", "delete", "index_version", "alias", "promote", "health",
            "rollback", "was_excluded", "excluded")

#: 어댑터가 자기를 밝히는 속성 — 계약(메서드)이 아니다. 검색기도 같은 형태를 갖는다
IDENTITY_ATTRS = {"index_id", "version"}


class _Lane:
    def __init__(self, v): self.value = v


class _Chunk:
    """▲ **검색기가 읽는 필드를 다 갖춘다** — 빠뜨리면 계약이 아니라 픽스처가 터진다."""

    def __init__(self, cid, text, lane="table", page=1):
        self.chunk_id, self.content = cid, text
        # 🔴 **진짜 스키마를 쓴다** — 가짜 Span 으로 우회하면 계약을 안 재는 셈이다
        self.lane, self.span = _Lane(lane), Span(page_start=page, page_end=page)
        self.facets: dict = {}


class _Meta:
    """`EmbeddingResult` 자리. 색인이 읽는 필드만."""
    def __init__(self, cid): self.chunk_id, self.normalized = cid, True


def _embed(keep):
    """길이에 비례한 1차원 방향 벡터. **결정적**이어야 한다."""
    V = np.asarray([[float(len(c.content)), 1.0] for c in keep], dtype=np.float32)
    return V, [_Meta(c.chunk_id) for c in keep]


# ── ① 계약이 작다 ────────────────────────────────────────────────────────
def test_contract_is_only_plan_build_search():
    """🔴 **측정 없이 계약부터 만들지 않는다.** 필요가 관측되면 그때 넓힌다."""
    public = {n for n in dir(IndexBase) if not n.startswith("_")} - IDENTITY_ATTRS
    assert public <= {"plan", "build", "search", "capability"}, f"계약이 넓어졌다 — {public}"


@pytest.mark.parametrize("name", DEFERRED)
def test_deferred_api_is_absent(name: str):
    assert not hasattr(MemoryDenseIndex, name), (
        f"`{name}` 이 생겼다 — 넣기로 했다면 **왜** 를 DEFERRED 에서 빼며 적는다")


def test_index_kind_is_registered():
    """▲ `_BUILTIN_MODULES` 에 빠뜨리면 **조용히 안 보인다** (registry 머리말의 실측)."""
    assert registry.get("index", "memory_dense") is MemoryDenseIndex
    assert "rag.indexes" in registry._BUILTIN_MODULES


# ── ② excluded 는 build 가 소유한다 ──────────────────────────────────────
def test_build_owns_the_disposition():
    chunks = [_Chunk("a", "x" * 10), _Chunk("big", "y" * 100), _Chunk("b", "z" * 20)]
    ix = MemoryDenseIndex()
    r = ix.build(chunks, embed=_embed, max_chars=50)
    assert r.indexed_ids == ("a", "b")
    assert r.excluded_ids == ("big",)
    assert r.excluded[0].reason == "chars>50"


def test_disposition_separates_three_states():
    """🔴 *"검색이 못 찾았다"* · *"색인에서 빠졌다"* · *"입력에도 없었다"* 를 가른다.

    Q06 이 실제로 이 구분으로 판정된 문항이다 — 검색 실패가 아니라 **원리적 불가**였다.
    """
    ix = MemoryDenseIndex()
    r = ix.build([_Chunk("a", "x" * 10), _Chunk("big", "y" * 100)],
                 embed=_embed, max_chars=50)
    assert r.disposition("a") == "indexed"
    assert r.disposition("big") == "excluded"
    assert r.disposition("한 번도 안 낸 것") == "not_submitted"


def test_oversized_is_dropped_not_truncated():
    """🔴 **자르지 않는다.** 잘라 넣으면 뒷부분이 사라진 것을 아무도 모른다."""
    big = _Chunk("big", "y" * 100)
    ix = MemoryDenseIndex()
    r = ix.build([big], embed=_embed, max_chars=50)
    assert r.indexed_ids == () and len(r.excluded) == 1
    assert r.excluded[0].detail["chars"] == 100      # 원래 길이가 남는다


def test_plan_and_build_agree():
    """`plan` 을 공개했어도 **규칙은 한 곳**이다 — 두 벌이면 곧 갈라진다."""
    chunks = [_Chunk("a", "x" * 10), _Chunk("big", "y" * 100)]
    ix = MemoryDenseIndex()
    keep, excl = ix.plan(chunks, max_chars=50)
    r = ix.build(chunks, embed=_embed, max_chars=50)
    assert tuple(c.chunk_id for c in keep) == r.indexed_ids
    assert excl == r.excluded


def test_result_carries_no_verdict():
    """🔴 처분은 **사실**이다 — 점수도 합격선도 갖지 않는다."""
    fields = set(IndexBuildResult.__dataclass_fields__)
    assert fields == {"indexed_ids", "excluded"}
    assert set(IndexExclusion.__dataclass_fields__) == {"chunk_id", "reason", "detail"}


def test_search_before_build_fails_loudly():
    with pytest.raises(RuntimeError, match="build"):
        MemoryDenseIndex().search([1.0, 0.0], 3, {})


# ── ③ 검색이 기존 경로와 정확히 같다 ──────────────────────────────────────
def test_search_is_identical_to_dense_exact():
    """🔴 **감싼다. 다시 쓰지 않는다** — 부동소수 한 줄이 달라도 순위가 뒤집힌다."""
    chunks = [_Chunk(f"c{i}", "x" * (i + 1) * 5) for i in range(6)]
    V, meta = _embed(chunks)
    by_id = {c.chunk_id: c for c in chunks}
    q = np.asarray([12.0, 1.0], dtype=np.float32)
    cfg = {"metric": "cosine"}

    old = DenseExactRetriever(V, meta, by_id).search(q, 4, cfg)
    new = MemoryDenseIndex.from_vectors(V, meta, by_id).search(q, 4, cfg)
    assert [h.chunk_id for h in old.hits] == [h.chunk_id for h in new.hits]
    assert [h.rank for h in old.hits] == [h.rank for h in new.hits]
    # 🔴 **float 까지 정확히 같다** — 근사 비교를 쓰지 않는다
    assert [h.score for h in old.hits] == [h.score for h in new.hits]


def test_memory_index_does_not_reimplement_scoring():
    """정적으로도 고정한다 — 다음 사람이 *"성능 때문에"* 다시 쓰기 시작하면 걸린다."""
    tree = ast.parse((ROOT / "rag" / "indexes" / "memory.py").read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not ({"argsort", "linalg", "dot"} & names), "색인이 점수를 다시 구현한다"


# ── ④ 파일 형식을 아는 주체를 한 곳으로 ──────────────────────────────────
def test_embed_run_does_not_decide_exclusion_itself():
    """🔴 처분 규칙이 러너로 되돌아가면 걸린다 (audit C3)."""
    src = (ROOT / "runners" / "embed_run.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    called = {n.func.attr for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    # 🔴 **P0-1 이후 처분은 candidate 경계에서 받는다** (P-061). 청크 경로 `plan()` 을
    # 다시 부르면 그건 `IndexCandidate` 를 **우회**하는 것이다 — 둘 다 막는다.
    # ▲ 앞 판은 `"plan" in called` 였고 P-061 배선 뒤 깨졌다 `[2026-09-28]` —
    # 의도(처분은 색인이 소유)는 지켜졌는데 **메서드 이름을 글자로 대조**하고 있었다
    assert "plan_candidates" in called, "embed_run 이 처분을 candidate 경계로 받지 않는다 (P-061)"
    assert "plan" not in called, "청크 경로 plan() 을 다시 부른다 — IndexCandidate 우회 (P-061)"
    # `len(c.content) > EMBED_MAX_CHARS` 같은 판정을 러너가 다시 갖지 않는다
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and "EMBED_MAX_CHARS" in ast.unparse(n):
            pytest.fail(f"러너가 한도 판정을 다시 한다 — {ast.unparse(n)[:50]}")
