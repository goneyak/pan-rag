"""프로젝트 루트를 **한 곳에서만** 정한다.

🔴 **왜 이 파일이 생겼나 `[실측 2026-09-16]`** — runner 27개가 각자
`Path(__file__).resolve().parents[2]` 로 루트를 계산하고 있었다. 그 자리는 `lab/bin/` 이었고,
`runners/` 로 올라오면서 깊이가 하나 줄었는데 **아무도 안 고쳤다.** 결과가
`<pan-rag 의 부모>` — **폴더 밖**을 가리킨다. 배포본을 다른 경로에 풀면 깨진다.

**테스트 170건이 이걸 못 잡았다.** 그 27개를 아무도 import 하지 않기 때문이다
(그래서 `tests/test_paths.py` 가 import 자체를 건다).

각자 세는 대신 여기를 부른다. 깊이가 바뀌면 고칠 자리도 하나다.
"""
from __future__ import annotations

from pathlib import Path

# 이 파일은 `rag/` 안에 있다 → 부모의 부모가 프로젝트 루트
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return PROJECT_ROOT


__all__ = ["PROJECT_ROOT", "project_root"]
