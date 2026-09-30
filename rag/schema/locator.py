"""위치 — **원문 어디인가** 를 말하는 단 하나의 타입 (P-064 · P0-3).

신설이 아니라 **추출**이다. 층 3 `NormalizedElement` 가 이미 `unit`(자유 문자열) ·
`page_no`(정수 순번, 없을 수 있음) · `ref`(코퍼스별 자유 참조) 세 필드로 위치를 말하고 있었다.
그 셋을 이름 있는 타입으로 뽑아서, 층마다 제각각이던 위치 표현(타입 6종 + dict 1종)이
**한 모양으로 수렴할 자리**를 만든다. 계약 정본은 `knowledge/locator-contract.md`.

🔴 **모르는 위치를 지어내지 않는다.** 위치를 모르면 `Locator` 가 아니라 `None` 이다 —
`page=1` 도 `unit="unknown"` 도 가짜 위치다. 쪽 없는 HTML 에 1쪽을 붙이면 인용에
거짓 `p.1` 이 찍힌다(실측 2026-09-28 · log v14).

범위(여러 단위에 걸치는 청크·근거)는 이 타입이 아니라 `Span` 이다 — 단일 위치를
범위로 감싸지 않는다.
"""
from __future__ import annotations

# 정의는 `rag.schema.document` 에 있다 — 여기 두면 document ↔ locator 순환 import 가 된다
# (RawUnit 이 Locator 를 쓰고, Locator 는 document 의 StrictModel 을 쓴다). 공개 경로는 이 모듈이다
from rag.schema.document import Locator

__all__ = ["Locator"]
