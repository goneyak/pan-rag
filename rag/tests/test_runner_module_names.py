"""러너 파일명이 **표준 라이브러리를 가리지 않는지** 본다.

🔴 **왜 필요한가** `[09-21 실측]` — `runners/profile.py` 가 표준 `profile` 을 가렸다.
`run.sh` 가 `python runners/<러너>.py` 로 실행하면 파이썬이 `runners/` 를
**`sys.path[0]` 에 자동 삽입**하므로, 같은 이름의 표준 모듈이 통째로 가려진다.
transformers 가 그걸 집어 리랭커가 *"의존성 없음"* 으로 죽었고 **원인을 이틀 못 찾았다.**

▲ **`profile` 하나만 금지하지 않는다** — 그러면 `runners/json.py` 가 같은 사고를 낸다.
막는 것은 **원인 부류**다.
"""
from __future__ import annotations

import sys
from pathlib import Path

RUNNERS = Path(__file__).resolve().parents[2] / "runners"


def test_러너_파일명이_표준_모듈을_가리지_않는다():
    names = {p.stem for p in RUNNERS.glob("*.py") if not p.name.startswith("_")}
    shadowed = sorted(names & sys.stdlib_module_names)
    assert not shadowed, (
        f"러너 파일명이 표준 모듈을 가린다: {shadowed}\n"
        f"  `run.sh` 가 `runners/` 를 sys.path[0] 에 넣으므로 그 표준 모듈이 통째로 가려진다.\n"
        f"  → 파일명을 바꾼다(CLI 이름은 `run.sh` 에서 그대로 유지할 수 있다).\n"
        f"  실제 사고: `profile.py` → transformers 가 표준 profile 을 못 찾아 리랭커가 죽었다")


def test_검사가_실제로_무언가를_보고_있다():
    """🔴 분모가 0이면 통과는 *'안 쟀다'* 와 구별되지 않는다."""
    names = {p.stem for p in RUNNERS.glob("*.py") if not p.name.startswith("_")}
    assert len(names) > 20, f"러너를 {len(names)}개만 봤다 — 경로가 틀렸을 수 있다: {RUNNERS}"
