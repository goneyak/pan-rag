"""별건 A — **구성 불일치가 "검색 실패"로 위장하지 못하게 한다.**

`[09-21 실측]` `eval_run.load_index()` 는 벡터를 artifact 에서 읽고 청크는 다시 만든다.
`RAGKIT_INDEX_RUN` 과 `RAGKIT_TABLE_CHUNKER` 가 어긋나면 `chunk_id` 가 안 맞아
조인이 비는데, **에러가 아니라 retrieval miss 로 보인다.**
"""
from __future__ import annotations

import pytest

from rag.indexes import IndexCompatibilityError, check_chunk_compatibility


def test_같은_구성이면_통과한다():
    """artifact id 가 전부 재생성분에 있으면 선다는 말이 없다."""
    ids = {f"doc::e{i}" for i in range(100)}
    check_chunk_compatibility(ids, ids, index_run="R4", edition="m2026-07-r2")


def test_재생성분이_더_넓어도_통과한다():
    """`⊆` 다. 색인이 **제외**한 청크는 재생성분에만 있을 수 있다 (한도 초과 등)."""
    art = {f"doc::e{i}" for i in range(100)}
    gen = art | {"doc::e999"}                       # excluded 였던 표 전체
    check_chunk_compatibility(art, gen, index_run="R4", edition="m2026-07-r2")


def test_전부_어긋나면_선다():
    """`R4`(both) artifact 를 `block` 구성으로 읽은 상황 — 조인이 통째로 빈다."""
    art = {f"doc::e65::row{i:03d}" for i in range(100)}
    gen = {"doc::e65"}                              # block 은 표 한 장이 청크다
    with pytest.raises(IndexCompatibilityError) as e:
        check_chunk_compatibility(art, gen, index_run="R4", edition="m2026-07-r2")
    msg = str(e.value)
    assert "R4" in msg and "m2026-07-r2" in msg
    assert "0/100" in msg                           # 맞춘 것이 0 임을 **숫자로** 말한다


def test_부분_불일치도_선다():
    """🔴 `99/100` 을 통과시키면 같은 결함이 **축소판으로** 남는다.

    그 경우 점수는 멀쩡해 보이고 한 문항만 조용히 틀린다 — 오늘 Q06 이 그 모양이었다.
    """
    art = {f"doc::e{i}" for i in range(100)}
    gen = art - {"doc::e42"}
    with pytest.raises(IndexCompatibilityError) as e:
        check_chunk_compatibility(art, gen, index_run="R4", edition="m2026-07-r2")
    assert "99/100" in str(e.value)
    assert "doc::e42" in str(e.value)               # **무엇이** 빠졌는지 말한다


def test_빈_색인을_돌려주지_않는다():
    """불일치는 **빈 결과**가 아니라 **예외**여야 한다.

    빈 색인을 돌려주면 그 위의 채점이 전부 `retrieval_miss` 로 나오고,
    그건 *"검색이 못 찾았다"* 와 구별되지 않는다.
    """
    with pytest.raises(IndexCompatibilityError):
        check_chunk_compatibility({"a"}, set(), index_run="R9", edition="ed")


# ── 본문 대조 (P0-2 2b) ─────────────────────────────────────────────────
from types import SimpleNamespace

from rag.indexes import check_chunk_content
from rag.schema.embedding import input_hash


def _rows(texts: dict[str, str], prefix: str = "") -> list[dict]:
    return [{"chunk_id": k, "input_hash": input_hash(prefix + v), "input_source": "content",
             "document_prefix": prefix} for k, v in texts.items()]


def _gen(texts: dict[str, str]) -> dict:
    return {k: SimpleNamespace(content=v, content_raw=None) for k, v in texts.items()}


def test_본문이_같으면_통과한다():
    t = {f"d::e{i}": f"본문 {i}" for i in range(20)}
    check_chunk_content(_rows(t), _gen(t), index_run="R4", edition="m")


def test_id는_맞는데_본문이_다르면_선다():
    """`[실측 2026-09-28]` R4 artifact + `repeat_header=off` 재생성 = id 100/100 · 본문 34/100.
    `check_chunk_compatibility` 는 통과시킨다 — **이 함수가 없으면 다른 본문으로 채점한다.**"""
    art = {f"d::e10::row{i:03d}": f"제목 | 헤더 | 값{i}" for i in range(10)}
    gen = {k: v.replace("헤더 | ", "") for k, v in art.items()}       # 헤더 반복 off
    with pytest.raises(IndexCompatibilityError) as e:
        check_chunk_content(_rows(art), _gen(gen), index_run="R4", edition="m")
    assert "0/10" in str(e.value)


def test_prefix가_붙은_입력도_대조한다():
    """해시는 **모델에 보낸 문자열**(prefix 포함)의 것이다 — prefix 를 빼고 재면 전부 틀린다."""
    t = {"d::e1": "본문"}
    check_chunk_content(_rows(t, prefix="passage: "), _gen(t), index_run="R", edition="m")


def test_대조_불가능한_input_source는_통과가_아니라_실패다():
    """못 잰 것을 맞다고 하지 않는다."""
    rows = [{"chunk_id": "d::e1", "input_hash": "x", "input_source": "summary"}]
    with pytest.raises(IndexCompatibilityError, match="대조할 수 없다"):
        check_chunk_content(rows, _gen({"d::e1": "본문"}), index_run="R", edition="m")


def test_재생성분에_없는_id는_여기서_판정하지_않는다():
    """id 누락은 `check_chunk_compatibility` 의 몫 — 둘이 같은 것을 두 번 말하지 않는다."""
    rows = _rows({"d::e1": "a", "d::e2": "b"})
    check_chunk_content(rows, _gen({"d::e1": "a"}), index_run="R", edition="m")


# ── P0-4a L2 — 레인 간 chunk_id 겹침 ────────────────────────────────────────────────
from rag.indexes import check_no_duplicate_chunk_ids


def test_다른_문서의_레인은_겹치지_않아_통과한다():
    seen = {f"a::e{i}" for i in range(10)}
    check_no_duplicate_chunk_ids(seen, (f"b::e{i}" for i in range(10)),
                                 index_run="R4", edition="b")


def test_같은_document_id_의_두_레인은_선다():
    """`m2026-07.parsed.json` 과 `m2026-07-r2.parsed.json` 은 둘 다 document_id `m2026-07` 이다.
    chunk_id 가 `{document_id}::e{n}` 이라 **똑같은 id** 를 낸다 — 뒤 레인이 앞 레인을 덮는다."""
    seen = {f"m2026-07::e{i}" for i in range(50)}
    with pytest.raises(IndexCompatibilityError) as e:
        check_no_duplicate_chunk_ids(seen, (f"m2026-07::e{i}" for i in range(50)),
                                     index_run="R4", edition="m2026-07-r2")
    msg = str(e.value)
    assert "50" in msg and "m2026-07-r2" in msg
    assert "따로 색인" in msg                       # fusion 이 아니라 분리라는 처방까지 말한다


def test_한_건만_겹쳐도_선다():
    check_no_duplicate_chunk_ids(set(), ["x::e1"], index_run="R", edition="x")
    with pytest.raises(IndexCompatibilityError):
        check_no_duplicate_chunk_ids({"x::e1"}, ["x::e1", "x::e2"], index_run="R", edition="x")
