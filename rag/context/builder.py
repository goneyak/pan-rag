"""층 10 — **컨텍스트 구성.** 검색된 것과 LLM 에 들어가는 것은 같지 않다 (RUNBOOK §10).

🔴 **왜 생겼나 — `[09-21 실측]`.** 이 층이 비어 있었고, 그 책임이 두 곳에 흩어져 있었다.

    runner       `hits[:context_k]` — **두 번** 나온다 (관문용 · 생성용). 선택 규칙이 두 벌이다
    generator    `_build_context()` 가 drop · truncate · 문자 예산 · 포맷을 **전부** 소유

즉 *"검색이 5개를 줬는데 생성이 1개만 봤다"* 가 **생성기 안에서** 결정됐다.
그러면 컨텍스트 정책을 바꾸는 실험이 **생성기 어댑터를 고치는 일**이 되고,
어댑터가 둘이 되는 순간 정책도 둘이 된다.

## 이 모듈이 모르는 것

network · model · 환경변수 · 토크나이저. **결정적(deterministic) 라이브러리 코드**다.
같은 입력에 늘 같은 문자열이 나온다 — 그래서 회귀를 **문자 단위로** 잴 수 있다.

## ▲ 이번에 바꾸지 않은 것 — **문자 예산 그대로**

`max_context_chars` 를 토큰 예산으로 바꾸는 것은 **behavior change** 다.
책임 분리와 섞으면 *"결과가 달라진 게 분리 때문인가 예산 때문인가"* 를 못 가른다.
토큰 예산은 필요가 측정된 뒤 이 자리에서 바꾼다.

## 🔴 `retrieval_k` 와 `context_k` 는 다른 축이다

    retrieval_k   검색기가 몇 개 가져오나
    context_k     그중 생성 후보로 몇 개까지 쓰나   ← **이 모듈이 소유한다**

검색 폭까지 여기서 정하기 시작하면 책임이 다시 섞인다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rag.chunkers.base import estimate_tokens
from rag.context.citation import render_span
from rag.generators.base import ContextChunk

from rag import registry

#: 🔴 **이 아래로 남으면 새 조각을 시작하지 않는다.** 머리말만 들어가고 본문이 없는
#: 조각이 생기면 근거인 척하는 빈칸이 된다. 값은 기존 동작 그대로다
MIN_ROOM = 200


@dataclass(frozen=True)
class ContextPackage:
    """생성기에 들어갈 것 + **무엇이 어떻게 조정됐나**.

    🔴 **판정이 없다.** *"좋은 컨텍스트인가"* 는 골든셋이 재고 여기는 사실만 담는다.
    ▲ 담은 항목은 **지금 실제로 소비되는 것뿐**이다 — `AnswerResult`(ids·chars·개수),
    `answer_run` 리포트(버림·자름), 인용 관문(후보의 rank). 더 올리지 않는다.
    """

    context: str
    #: `context_k` 로 고른 **후보 전체**. 예산에 밀려 빠진 것도 들어 있다 —
    #: 사전 검사에만 사용한다. 사후 검증은 delivered 를 사용한다
    items: tuple[ContextChunk, ...]
    #: Exact body fragments rendered into context, preserving original retrieval ranks.
    delivered: tuple[ContextChunk, ...]
    included_ids: tuple[str, ...]
    dropped_ids: tuple[str, ...]
    truncated_ids: tuple[str, ...]
    context_chars: int
    # ▲ **추정치**다 — `chunkers.base.estimate_tokens`(글자/1.79, bge-m3 실측 중앙값)로 센다. 예산은 여전히
    # **글자 수**(`max_context_chars`)다: 생성 모델별 토크나이저가 없어 토큰 예산으로 바꾸면 추측이 되고,
    # 바꾸는 순간 behavior change 다(모듈 docstring). 여기선 **재서 기록만** 한다 — README "남은 결합"
    estimated_tokens: int = 0

    def as_pairs(self) -> list[tuple[str, str]]:
        """관문(인젝션·반출)이 보는 형태. **선택 규칙을 다시 적용하지 않는다.**"""
        return [(c.chunk_id, c.content) for c in self.items]

    def delivered_pairs(self) -> list[tuple[str, str]]:
        return [(c.chunk_id, c.content) for c in self.delivered]

    def raw_meta(self) -> dict[str, Any]:
        """기존 `AnswerResult.raw_meta` 와 **같은 모양** — 런 파일 형식을 바꾸지 않는다."""
        return {"used": list(self.included_ids), "dropped": list(self.dropped_ids),
                "truncated": list(self.truncated_ids), "context_chars": self.context_chars}


class MissingContextError(ValueError):
    """A selected retrieval hit has no authoritative source chunk."""


@registry.register("context_builder", "budget_chars")
class ContextBuilder:
    """후보를 고르고 · 예산에 맞추고 · 문자열로 만든다. **그게 전부다.**"""

    builder_id = "budget_chars"
    version = "1"

    def __init__(self, *, context_k: int, max_context_chars: int) -> None:
        """🔴 **기본값이 없다** — 예산과 후보 수는 구성이지 상수가 아니다."""
        self.context_k = int(context_k)
        self.max_context_chars = int(max_context_chars)

    # ── 선택 ─────────────────────────────────────────────────────────────
    def select(self, hits: Sequence, chunks_by_id: Mapping) -> tuple[ContextChunk, ...]:
        """`context_k` 만큼 고르고 청크 본문을 붙인다. **선택 규칙은 여기 한 곳이다.**

        본문을 못 찾으면 미검증 preview 를 전송하지 않고 실패한다.
        """
        out = []
        for h in hits[:self.context_k]:
            c = chunks_by_id.get(h.chunk_id)
            if c is None:
                raise MissingContextError("selected hit has no authoritative source chunk")
            out.append(ContextChunk(
                rank=h.rank, chunk_id=h.chunk_id,
                content=c.content, edition=c.edition,
                lane=c.lane.value, span=c.span))
        return tuple(out)

    # ── 조립 ─────────────────────────────────────────────────────────────
    def assemble(self, items: Sequence[ContextChunk]) -> ContextPackage:
        """예산에 맞춰 붙인다. 🔴 **조용히 버리지 않는다** — 버린 것도 자른 것도 남긴다.

        ▲ 이 본문은 `DatabricksChatGenerator._build_context()` 에서 **그대로 옮겨온 것**이다.
        다시 쓰면 *"전후 동일"* 을 보증할 수 없다.
        """
        parts, used, total, dropped, truncated = [], [], 0, [], []
        delivered = []
        for c in items:
            # 🔴 위치 표시는 렌더러 한 곳 — 여기서 page_start 를 직접 해석하지 않는다 (P-064 ⑦).
            # PDF(`unit=page`)는 전과 같은 `p.N`, HTML 은 `dom …`, 모르면 `위치 미상`
            head = f"[{c.rank}] ({c.edition or '?'} {render_span(c.span)} · {c.lane or '?'})"
            body = c.content
            room = self.max_context_chars - total
            if room <= MIN_ROOM:
                dropped.append(c.chunk_id)      # 🔴 조용히 버리지 않는다
                continue
            if len(body) > room:
                body = body[:room]
                truncated.append(c.chunk_id)
            parts.append(f"{head}\n{body}")
            delivered.append(c.model_copy(update={"content": body}))
            used.append(c.chunk_id)
            total += len(body)
        ctx = "\n\n".join(parts)
        return ContextPackage(
            context=ctx, items=tuple(items), delivered=tuple(delivered),
            included_ids=tuple(used), dropped_ids=tuple(dropped),
            truncated_ids=tuple(truncated), context_chars=total,
            estimated_tokens=estimate_tokens(ctx))

    def build(self, hits: Sequence, chunks_by_id: Mapping) -> ContextPackage:
        return self.assemble(self.select(hits, chunks_by_id))
