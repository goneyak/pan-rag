"""층 10 — **컨텍스트 구성**이 생성기에서 분리됐는지 고정한다 (RUNBOOK §10).

🔴 **왜 이 파일이 필요한가 — `[09-21 실측]`.** 실제 런 12건에서
`dropped = 0 · truncated = 0` 이었다. **두 분기가 한 번도 안 돌았다.**
실데이터 기준선만 대조하면 옮기면서 망가뜨려도 못 잡는다.

⇒ 아래는 **새 정책을 만드는 것이 아니라 기존 동작을 characterization 으로 고정**하는 것이다.
값이 바뀌어야 한다면 그건 이 테스트를 **의도적으로 고치는 일**이어야 한다.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rag.context import MIN_ROOM, ContextBuilder, ContextPackage
from rag.generators.base import ContextChunk
from rag.schema.chunk import Span

ROOT = Path(__file__).resolve().parents[2]


def _chunk(cid: str, n: int, rank: int = 1) -> ContextChunk:
    return ContextChunk(rank=rank, chunk_id=cid, content="x" * n,
                        edition="e1", span=Span(unit="page", page_start=3, page_end=3), lane="table")


def _head(c: ContextChunk) -> str:
    # 🔴 **문자열을 박아 둔다** — PDF(`unit=page`) 머리말은 3d 전과 바이트 동일해야 한다(P-064 ⑨).
    # 렌더러로 기대값을 만들면 렌더러가 바뀌어도 이 테스트가 같이 따라가서 못 잡는다
    return f"[{c.rank}] ({c.edition} p.3 · {c.lane})"


# ── A. 예산 안에 다 들어간다 ──────────────────────────────────────────────
def test_everything_fits():
    items = [_chunk("a", 100, 1), _chunk("b", 100, 2)]
    pkg = ContextBuilder(context_k=5, max_context_chars=12000).assemble(items)
    assert pkg.included_ids == ("a", "b")
    assert pkg.dropped_ids == () and pkg.truncated_ids == ()
    assert pkg.context_chars == 200
    assert pkg.context == f"{_head(items[0])}\n{'x'*100}\n\n{_head(items[1])}\n{'x'*100}"


# ── B. 마지막 조각이 잘린다 ───────────────────────────────────────────────
def test_last_one_is_truncated():
    """🔴 **자른 사실이 남아야 한다** — 안 남으면 근거가 왜 짧은지 아무도 모른다."""
    # ▲ 남은 자리가 `MIN_ROOM` 보다 **커야** 자른다. 같거나 작으면 버린다 —
    #   실측으로 확인했다(600 이면 남은 자리 200 = MIN_ROOM 이라 `b` 가 **버려진다**)
    items = [_chunk("a", 400, 1), _chunk("b", 400, 2)]
    pkg = ContextBuilder(context_k=5, max_context_chars=700).assemble(items)
    assert pkg.included_ids == ("a", "b")
    assert pkg.truncated_ids == ("b",)
    assert pkg.context_chars == 700                  # 400 + (700-400)
    assert pkg.context.endswith("x" * 300)
    assert pkg.delivered_pairs() == [("a", "x" * 400), ("b", "x" * 300)]
    assert [c.rank for c in pkg.delivered] == [1, 2]

    # 경계 바로 아래 — 자르지 않고 **버린다**
    edge = ContextBuilder(context_k=5, max_context_chars=600).assemble(items)
    assert edge.included_ids == ("a",) and edge.dropped_ids == ("b",)
    assert edge.truncated_ids == ()


# ── C. 뒤 조각이 통째로 빠진다 ────────────────────────────────────────────
def test_tail_is_dropped_when_room_is_too_small():
    """▲ 남은 자리가 `MIN_ROOM` 이하면 **시작하지 않는다** — 머리말만 든 빈 조각을 막는다."""
    items = [_chunk("a", 450, 1), _chunk("b", 100, 2), _chunk("c", 100, 3)]
    pkg = ContextBuilder(context_k=5, max_context_chars=500).assemble(items)
    assert pkg.included_ids == ("a",)
    assert pkg.dropped_ids == ("b", "c")             # 남은 자리 50 ≤ MIN_ROOM
    assert pkg.truncated_ids == ()
    assert pkg.context_chars == 450


def test_min_room_boundary_is_exclusive():
    """경계를 박는다 — `room <= MIN_ROOM` 이면 버린다(같으면 버린다)."""
    cb = ContextBuilder(context_k=5, max_context_chars=300 + MIN_ROOM)
    # 첫 조각이 300 → 남은 자리 정확히 MIN_ROOM → 버린다
    pkg = cb.assemble([_chunk("a", 300, 1), _chunk("b", 10, 2)])
    assert pkg.included_ids == ("a",) and pkg.dropped_ids == ("b",)
    # 한 자 적게 쓰면 남은 자리가 MIN_ROOM+1 → 들어간다
    pkg2 = cb.assemble([_chunk("a", 299, 1), _chunk("b", 10, 2)])
    assert pkg2.included_ids == ("a", "b")


# ── D. context_k 가 후보를 자른다 ─────────────────────────────────────────
def test_context_k_limits_candidates():
    """🔴 `retrieval_k` 와 다른 축이다 — 검색 폭은 이 모듈이 정하지 않는다."""
    class _Hit:
        def __init__(self, cid, rank): self.chunk_id, self.rank = cid, rank
        content_preview = "미리보기"
        edition = None
    hits = [_Hit(f"h{i}", i + 1) for i in range(10)]
    from types import SimpleNamespace
    chunks = {h.chunk_id: SimpleNamespace(content="source", edition=None,
              lane=SimpleNamespace(value="text"), span=None) for h in hits[:3]}
    pkg = ContextBuilder(context_k=3, max_context_chars=12000).build(hits, chunks)
    assert [i.chunk_id for i in pkg.items] == ["h0", "h1", "h2"]
    assert pkg.included_ids == ("h0", "h1", "h2")


def test_missing_chunk_fails_closed():
    """Unverified previews are not authoritative evidence (A06)."""
    class _Hit:
        chunk_id, rank, content_preview, edition = "없는것", 1, "미리보기", None
    from rag.context.builder import MissingContextError
    with pytest.raises(MissingContextError, match="authoritative"):
        ContextBuilder(context_k=5, max_context_chars=12000).build([_Hit()], {})


# ── E. 빈 컨텍스트 ────────────────────────────────────────────────────────
def test_empty_is_empty_not_a_crash():
    pkg = ContextBuilder(context_k=5, max_context_chars=12000).assemble([])
    assert pkg.context == "" and pkg.context_chars == 0
    assert pkg.included_ids == () and pkg.items == ()


# ── 계약 ─────────────────────────────────────────────────────────────────
def test_package_carries_only_what_is_consumed():
    """▲ **지금 실제로 소비되는 것만** 올린다 — 더 올리면 계약이 추정이 된다."""
    assert set(ContextPackage.__dataclass_fields__) == {
        "context", "items", "delivered", "included_ids", "dropped_ids", "truncated_ids",
        "context_chars",
        "estimated_tokens"}   # 소비처: `pipeline/runner.py` LLM span 속성 (진단) — 예산은 여전히 글자 수


def test_raw_meta_shape_is_unchanged():
    """🔴 런 파일 형식을 바꾸지 않는다 — `answer_run` 리포트가 이 키들을 읽는다."""
    pkg = ContextBuilder(context_k=5, max_context_chars=12000).assemble([_chunk("a", 10)])
    assert set(pkg.raw_meta()) == {"used", "dropped", "truncated", "context_chars"}


def test_builder_requires_both_axes():
    import inspect
    sig = inspect.signature(ContextBuilder.__init__)
    for n in ("context_k", "max_context_chars"):
        assert sig.parameters[n].default is inspect.Parameter.empty


def test_as_pairs_does_not_reapply_selection():
    """관문은 **선택된 후보 전체**를 본다 — 예산에 밀린 것도 이미 떠날 후보였다."""
    items = [_chunk("a", 450, 1), _chunk("b", 100, 2)]
    pkg = ContextBuilder(context_k=5, max_context_chars=500).assemble(items)
    assert [cid for cid, _ in pkg.as_pairs()] == ["a", "b"]   # 버려진 b 도 들어 있다
    assert pkg.delivered_pairs() == [("a", "x" * 450)]


# ── 생성기가 더는 소유하지 않는다 ─────────────────────────────────────────
def test_generator_no_longer_owns_context_policy():
    """🔴 **완료 조건 ①.** 되돌아가면 여기서 걸린다."""
    src = (ROOT / "rag" / "generators" / "databricks_chat.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_build_context" not in defined, "생성기가 컨텍스트를 다시 조립한다"
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in ("truncated", "dropped") \
           and isinstance(n.value, ast.Name):
            pytest.fail("생성기가 예산 판정을 다시 한다")


def test_context_layer_knows_no_network_or_env():
    """🔴 **완료 조건 ②** — deterministic library code 여야 한다."""
    src = (ROOT / "rag" / "context" / "builder.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not ({"os", "urllib", "requests", "socket", "argparse"} & mods)


def test_runner_selects_candidates_only_once():
    """🔴 전엔 `hits[:sp.context_k]` 가 러너에 **두 번** 있었다 — 선택 규칙이 두 벌."""
    src = (ROOT / "rag" / "pipeline" / "runner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    n = sum(1 for x in ast.walk(tree)
            if isinstance(x, ast.Subscript) and "context_k" in ast.unparse(x))
    assert n <= 1, f"러너가 후보를 {n}번 고른다 — 층 10 이 한 번만 골라야 한다"
