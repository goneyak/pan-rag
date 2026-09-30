"""runner 부팅 — 루트 해결과 `sys.path` 주입을 **한 곳에서** 한다.

runner 는 `rag` 를 import 하기 전이라 `rag.paths` 를 못 부른다(닭과 달걀).
그래서 경로를 실제로 세는 곳은 **이 파일 하나**이고, 나머지 runner 는
`from _boot import ROOT` 만 한다. 깊이가 바뀌면 고칠 자리가 하나다.

    from _boot import ROOT          # noqa: F401  sys.path 주입이 부수효과다
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # runners/ 의 부모 = 프로젝트 루트

for _p in (ROOT, ROOT / "runners"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 🔴 세는 자리는 둘(여기 · `rag/paths.py`)이고 **같은 곳을 가리켜야 한다.**
# 어긋나면 runner 와 패키지가 다른 루트를 보고 조용히 갈라진다 — 테스트가 대조한다
__all__ = ["ROOT"]
