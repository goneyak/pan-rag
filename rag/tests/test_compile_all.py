"""배포본의 모든 Python 파일이 **컴파일되는가** (2026-09-29 · 사용자 실측).

`runners/span_audit.py` 가 `continue` 를 루프 밖에 두고 있었다 — RUNBOOK·PARSING 은 그것을 게이트라 문서화했는데
`run.sh` 진입점이 없어 아무도 안 돌렸고, 835개 테스트가 그 파일을 import 하지 않아 못 잡았다.
테스트 수는 "배포본의 모든 파일이 실행 가능하다" 를 보증하지 않는다 — 이 테스트가 그 한 가지만 본다.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_python_file_compiles():
    bad = []
    for d in ("rag", "runners"):
        for p in sorted((ROOT / d).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                compile(p.read_text(encoding="utf-8"), str(p), "exec")
            except SyntaxError as e:
                bad.append(f"{p.relative_to(ROOT)}:{e.lineno} {e.msg}")
    assert bad == [], bad
