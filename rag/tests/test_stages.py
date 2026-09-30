"""RUNBOOK 단계 ↔ `rag/stages.py` — **정본이 둘이면 곧 갈라진다.**

`RUNBOOK.md` 는 *무엇을 · 왜 이 순서로 · 어떤 게이트를* 갖고,
`stages.py` 는 그 단계를 **기계가 읽을 수 있게** 옮긴 것이다.
한쪽만 고치면 `./run.sh parts` 가 없는 단계를 보여주거나 있는 단계를 빠뜨린다.

🔴 **여기서 막는다.** `CLAUDE.md` 규칙 — *"기계가 읽는 형식에는 그렇다고 표시한다.
스크립트가 파싱하는 표·머리말·마커를 바꾸면 검사가 조용히 죽는다."*
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag.stages import STAGES

RUNBOOK = Path(__file__).resolve().parents[2] / "RUNBOOK.md"
HEADING = re.compile(r"^## (\d+)\. (.+)$", re.M)


def runbook_stages() -> dict[str, str]:
    """`## <n>. <제목>` 만 읽는다. `0-a`·`0-b` 같은 보조 절은 단계가 아니다."""
    return {n: t for n, t in HEADING.findall(RUNBOOK.read_text(encoding="utf-8"))}


def test_every_runbook_stage_is_defined():
    missing = sorted(set(runbook_stages()) - {s["n"] for s in STAGES}, key=int)
    assert not missing, f"RUNBOOK 에 있는데 stages.py 에 없다: {missing}"


def test_no_invented_stages():
    extra = sorted({s["n"] for s in STAGES} - set(runbook_stages()), key=int)
    assert not extra, f"stages.py 에만 있다 — RUNBOOK 에 없는 단계를 지어냈다: {extra}"


def norm(t: str) -> str:
    """비교 전 정규화 — RUNBOOK 제목엔 🔴·`**` 강조가 섞인다. **뜻이 같으면 같다.**"""
    t = re.split(r"\s+[—–-]\s+", t)[0]              # 설명 꼬리를 자른다
    t = re.sub(r"[🔴▲✅◐○✗●]", "", t)                # 상태 마커
    t = t.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", t).strip()


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: f"§{s['n']}")
def test_title_matches_runbook(stage):
    """제목의 **앞부분**이 일치해야 한다 — RUNBOOK 은 뒤에 설명을 붙인다."""
    rb = runbook_stages().get(stage["n"])
    assert rb, f"§{stage['n']} 이 RUNBOOK 에 없다"
    a, b = norm(rb), norm(stage["title"])
    assert a in b or b in a, (
        f"§{stage['n']} 제목이 다르다\n  RUNBOOK : {a}\n  stages.py: {b}")


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: f"§{s['n']}")
def test_gate_kinds_are_sane(stage):
    """`auto` 는 registry 로 판정하고 `measure` 는 **재는 법**을 말해야 한다.

    안 그러면 `parts` 가 *"안 쟀다"* 를 보여주면서 **어떻게 재는지는 안 알려준다.**
    """
    for g in stage["gates"]:
        assert g["how"] in ("auto", "measure"), g
        if g["how"] == "auto":
            assert g.get("needs"), f"§{stage['n']}: auto 인데 needs 가 없다 — 판정 불가"
        else:
            assert g.get("cmd"), f"§{stage['n']}: measure 인데 재는 법이 없다 — {g['what']}"


def test_runbook_has_no_implementation_status():
    """🔴 RUNBOOK 에 구현 현황을 쓰지 않는다 (`CLAUDE.md`).

    현황은 `./run.sh parts` 가 만든다. 문서에 박으면 **바로 낡고, 낡은 줄 모른다.**
    ▲ 실제로 낡았다 — `[미구현]` 이 붙은 "선행 조건 Locator" 는 그날 풀렸는데
    표시가 그대로 남아 **거짓 정보**가 돼 있었다 (2026-09-16).
    """
    text = RUNBOOK.read_text(encoding="utf-8")
    found = re.findall(r"`?\[(?:미구현|수리 필요)[^\]]*\]`?", text)
    assert not found, (f"구현 현황이 RUNBOOK 에 들어왔다: {found} — "
                       f"`rag/stages.py` 의 게이트로 옮기고 `./run.sh parts` 가 말하게 한다")
