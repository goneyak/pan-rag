"""승격 게이트 — **조건이 실제로 막는지** 본다 (C-8).

🔴 **통과만 확인하면 게이트가 있는지 모른다.** 09-21 승격은 사람이 파일을 손으로 고쳐서 했고,
그때 *"무엇을 근거로 approved 인가"* 를 보증하는 것은 아무것도 없었다. 이 테스트가 그 자리다.

▲ `runners/` 를 import 한다 — `golden_promote` 는 최상위에서 아무것도 실행하지 않는다
(`to_evidence` 를 **지연 import** 하는 이유가 그것이다 · C1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

RUNNERS = Path(__file__).resolve().parents[2] / "runners"
sys.path.insert(0, str(RUNNERS))
import golden_promote as gp                                        # noqa: E402

# 근거 1개짜리 문항 둘 — `to_evidence` 가 읽는 최소 형태
ROWS = [
    {"id": "Q01", "q": "질문1", "answerable": True, "gold_docs": ["d1"],
     "gold_anchors": [{"doc": "d1", "page": 1, "label": "A", "values": ["1"],
                       "hit_type": "table", "row_unique": True}], "answer": "1"},
    {"id": "Q02", "q": "질문2", "answerable": True, "gold_docs": ["d1"],
     "gold_anchors": [{"doc": "d1", "page": 2, "label": "B", "values": ["2"],
                       "hit_type": "table", "row_unique": True}], "answer": "2"},
]
FULL = {"B:Q01": {"v": "ok"}, "B:Q02": {"v": "ok"},
        "AN:d1-1:0": {"v": "ok"}, "AN:d1-2:0": {"v": "ok"}}


def _v(d: dict) -> dict:
    """dict 판정을 러너가 읽는 형태로."""
    return gp.load_verdicts_from_obj(d) if hasattr(gp, "load_verdicts_from_obj") else _inline(d)


def _inline(d: dict) -> dict:
    out = {}
    for t, v in d.items():
        out[t] = [{"verdict": v.get("v"), "round": int(v.get("round", 1)),
                   "memo": v.get("m"), "after": v.get("after")}]
    return out


def test_전건_ok_면_통과한다():
    assert gp.check(ROWS, _v(FULL)) == []


def test_문항_판정이_없으면_막는다():
    """🔴 판정이 **없는 것**과 ok 인 것을 가르지 않으면 검토 없이 승격된다."""
    v = _v({k: x for k, x in FULL.items() if k != "B:Q02"})
    problems = gp.check(ROWS, v)
    assert any("Q02" in p and "없다" in p for p in problems)


def test_fix_로_끝나면_막는다():
    """fix 는 *고쳐야 한다* 는 뜻이지 통과가 아니다. 다음 라운드에서 ok 로 닫아야 한다."""
    v = _v({**FULL, "B:Q01": {"v": "fix", "m": "값 오타"}})
    assert any("Q01" in p and "fix" in p for p in gp.check(ROWS, v))


def test_마지막_라운드가_최종이다():
    """1차 fix → 2차 ok 는 **정상 경로**다. 라운드를 안 보면 이걸 실패로 읽는다."""
    v = dict(_v(FULL))
    v["B:Q01"] = [{"verdict": "fix", "round": 1, "memo": "오타", "after": None},
                  {"verdict": "ok", "round": 2, "memo": None, "after": None}]
    assert gp.check(ROWS, v) == []


def test_근거_판정이_모자라면_막는다():
    """🔴 C-8 ③ — **분모를 안 세면 "재서 0건" 과 "안 쟀다" 가 같아진다.**"""
    v = _v({k: x for k, x in FULL.items() if k != "AN:d1-2:0"})
    assert any("덮지 않았다" in p for p in gp.check(ROWS, v))


def test_사람이_본_값과_기록이_다르면_막는다():
    """C-8 ④ — 2차에서 본 값이 지금 값과 다르면 **그 사이에 누가 고친 것**이다."""
    v = _v({**FULL, "B:Q01": {"v": "ok", "after": {"answer": "999"}}})
    assert any("사람이 본 값과 기록이 다르다" in p for p in gp.check(ROWS, v))


def test_문제를_모아서_돌려준다():
    """처음 하나에서 멈추면 고치고 다시 돌리기를 반복한다 — 사람 검토는 그 왕복이 비싸다."""
    v = _v({"B:Q01": {"v": "fix"}})
    assert len(gp.check(ROWS, v)) >= 2


def test_판정_형식_둘을_다_받는다(tmp_path):
    """review export(JSON dict) · JSONL(round) — **라운드는 데이터지 파일 경계가 아니다** (C-8 ①)."""
    j = tmp_path / "v.json"; j.write_text(json.dumps(FULL), encoding="utf-8")
    assert gp.check(ROWS, gp.load_verdicts(j)) == []

    l = tmp_path / "v.jsonl"
    l.write_text("\n".join(json.dumps({"target": t, "verdict": x["v"], "round": 1})
                           for t, x in FULL.items()) + "\n", encoding="utf-8")
    assert gp.check(ROWS, gp.load_verdicts(l)) == []


def test_판정_형식이_아니면_선다(tmp_path):
    p = tmp_path / "bad.json"; p.write_text('{"B:Q01": "ok"}', encoding="utf-8")
    with pytest.raises(SystemExit):
        gp.load_verdicts(p)
