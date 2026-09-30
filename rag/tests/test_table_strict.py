"""이월 부채 "직렬화 fail-fast" — 칸 수 불일치를 세고(`ragged_rows`), `strict` 면 선다. 기본은 off(색인 본문 불변)."""
import pytest

from rag.chunkers.table_text import RaggedTable, ragged_rows, serialize

OK = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
BAD = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td></tr><tr><td>1</td><td>2</td><td>3</td></tr></table>"


def test_regular_table_has_no_ragged_rows():
    assert ragged_rows(OK) == [] and serialize(OK, strict=True) == serialize(OK)


def test_ragged_rows_are_counted_and_strict_stops():
    assert [(i, n) for i, n, _ in ragged_rows(BAD)] == [(1, 1), (2, 3)]
    assert serialize(BAD)                                  # 기본은 그대로 직렬화한다 — 기존 본문 불변
    with pytest.raises(RaggedTable, match="2행"):
        serialize(BAD, strict=True)
