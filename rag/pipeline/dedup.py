"""D7 — 중복 제거. **두 종류가 있고 처방이 반대다.**

`[실측 2026-09-15]` 이 코퍼스를 재보니:

    완전 동일 청크   6종 · 19개 (1,911 중 1%) — 전부 목차·섹션 제목·'여 백'
    판본 간 유사     같은 표가 5개 호에. **코사인 0.79** (MMR 진단에서 측정)

🔴 **둘을 같은 규칙으로 다루면 안 된다.**

  `exact`  완전 동일 — **지운다.** `[1. 주요 여건 점검]` 이 top-5 중 둘을 먹으면 순손실이다
  `near`   판본 간 유사 — 🔴 **지우면 안 된다.** `temporal_trend` 는 그 근사 중복 4개를
           **다 모아야** 답이 된다. MMR 이 이걸 깎아서 역효과가 났다(D-034)

그래서 기본은 **`exact` 만** 이다. `near` 는 옵션이고, 켜면 **판본이 같은 것끼리만** 본다 —
판본이 다르면 같은 표여도 다른 답이다(G-13·G-14).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Sequence

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub("", s or "")


def content_key(text: str) -> str:
    """공백을 지운 내용 해시. 파서가 띄어쓰기를 흔들기 때문에 공백을 세지 않는다(G-01)."""
    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()[:16]


def dedup_exact(items: Sequence[Any], get_text, get_key=None) -> tuple[list[Any], list[dict]]:
    """내용이 **완전히 같은** 뒤쪽 항목을 버린다. 앞쪽(상위 순위)을 남긴다.

    반환: `(남은 것, 버린 기록)`. 🔴 **버린 것을 기록으로 돌려준다** —
    조용히 줄이면 "왜 4개만 왔지" 를 못 짚는다.
    """
    seen: dict[str, Any] = {}
    kept, dropped = [], []
    for it in items:
        k = (get_key or content_key)(get_text(it))
        if k in seen:
            dropped.append({"kept": seen[k], "dropped": it, "key": k, "why": "exact"})
            continue
        seen[k] = it
        kept.append(it)
    return kept, dropped
