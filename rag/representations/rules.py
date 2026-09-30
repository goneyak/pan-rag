"""`rules` — 규칙 기반 색인 적격성. 축 ⑥ 의 첫 부품.

**무엇을 가르나** — 청크 본문과 표현 각각이 **검색 대상이 될 자격이 있나.**

🔴 **"본문이 비었다" 를 "색인하지 마라" 로 바로 읽지 않는다.** 그 청크에 생성 표현이
붙어 있으면 **표현 쪽이 검색 경로**다. 본문만 보고 버리면 도표가 통째로 사라진다.

🔴 **RUNBOOK §3 게이트 — *"지어낸 값이 색인에 없다"* 를 여기서 오독하지 않는다.**
게이트가 막는 것은 *생성문이 **원문인 척** 색인되는 것*이지 생성문 자체가 아니다.
그래서 판정은 **표시가 붙어 있나**(`generated` + `generated_by` + 원본 locator)로 본다 —
스키마가 이미 강제하므로 여기서는 **규칙으로 끌 수 있게만** 둔다.
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.representations.base import EligibilityBase
from rag.schema.chunk import Chunk
from rag.schema.representation import (ChunkEligibility, ChunkRepresentation,
                                       EligibilityOutcome, RepresentationKind)


@registry.register("eligibility", "rules")
class RulesEligibility(EligibilityBase):
    eligibility_id = "rules"
    version = "1"

    def judge(self, chunks: list[Chunk],
              representations: list[ChunkRepresentation],
              config: dict[str, Any]) -> list[ChunkEligibility]:
        allow_generated = bool(config.get("allow_generated", True))
        drop_types = {str(t) for t in config.get("drop_element_types", ["header", "footer"])}
        # ▲ 머리말·꼬리말은 검색에 무의미하다 (G-03). **기본값이지 상수가 아니다** —
        # 머리말에 지표명이 박히는 코퍼스가 있다. 설정으로 끈다

        reps_by_chunk: dict[str, list[ChunkRepresentation]] = {}
        for r in representations:
            reps_by_chunk.setdefault(r.chunk_id, []).append(r)

        out: list[ChunkEligibility] = []
        for c in chunks:
            # ── 본문 판정 ────────────────────────────────────────────
            body: ChunkEligibility
            if c.element_type.value in drop_types:
                # **설계대로 빼는 것**이다. 손실이 아니다 — outcome 이 그걸 구분한다
                body = self._verdict(c.chunk_id, None, EligibilityOutcome.EXCLUDED_BY_RULE,
                                     f"element_type={c.element_type.value} 는 검색에 무의미")
            elif not (c.content_raw or "").strip():
                # 🔴 표현이 있으면 **그쪽이 검색 경로**다 — 본문 부적격이 곧 손실이 아니다
                n = len(reps_by_chunk.get(c.chunk_id, []))
                body = self._verdict(
                    c.chunk_id, None,
                    EligibilityOutcome.EXCLUDED_BY_RULE if n else EligibilityOutcome.NO_SEARCH_PATH,
                    f"원문 없음 — 표현 {n}개가 검색 경로를 맡는다" if n
                    else "원문 없음 · 표현도 없음 — 🔴 **검색 경로가 없다**")
            else:
                body = self._verdict(c.chunk_id, None,
                                     EligibilityOutcome.INDEXABLE, "원문 있음")
            out.append(body)

            # ── 표현 판정 ────────────────────────────────────────────
            for r in reps_by_chunk.get(c.chunk_id, []):
                # 🔴 **`raw` 는 본문 판정을 약화시킬 수 없다** `[P0-1 · 2026-09-28]` —
                # `raw_representation()` 은 본문을 **복제**하므로, 본문이 규칙으로 빠졌는데
                # 그 복제가 `INDEXABLE` 이 되면 **규칙을 우회하는 경로**가 생긴다:
                # *청크에서 제외 → raw 표현으로 부활 → candidate → 색인*.
                # 그건 `IndexCandidate` 배선을 한 이유(적격성을 계약으로 집행)를 무력화한다.
                # ▲ **생성 표현은 독립 판단한다** — figure 본문이 `NO_SEARCH_PATH` 여도
                # 그 VLM 설명은 `INDEXABLE` 일 수 있다. 그게 표현 층의 존재 이유다
                if (r.kind is RepresentationKind.RAW
                        and body.outcome is not EligibilityOutcome.INDEXABLE):
                    out.append(self._verdict(
                        c.chunk_id, r.representation_id, body.outcome,
                        f"raw 는 본문 판정을 상속한다 — {body.reason}"))
                elif r.generated and not allow_generated:
                    out.append(self._verdict(c.chunk_id, r.representation_id,
                                             EligibilityOutcome.EXCLUDED_BY_RULE,
                                             "생성 표현을 이 구성에서는 색인하지 않는다"))
                else:
                    out.append(self._verdict(
                        c.chunk_id, r.representation_id, EligibilityOutcome.INDEXABLE,
                        f"{r.kind.value} · 생성물={r.generated} · 인용은 "
                        f"{','.join(r.source_element_ids)}"))
        return out


def unreachable(chunks_ids: list[str],
                verdicts: list[ChunkEligibility]) -> list[str]:
    """🔴 **§3 게이트가 세는 것** — 빼기로 한 것이 아니라 **못 찾게 된** 청크.

    `EXCLUDED_BY_RULE` 을 여기 넣지 않는 것이 요점이다. 넣었더니 머리말·꼬리말 56개가
    손실로 잡혀 리포트가 거짓 수를 냈다 (`EligibilityOutcome` 참조).
    """
    bad = {v.chunk_id for v in verdicts
           if v.outcome is EligibilityOutcome.NO_SEARCH_PATH}
    reachable = {v.chunk_id for v in verdicts if v.indexable}
    return [cid for cid in chunks_ids if cid in bad and cid not in reachable]


def has_search_path(chunk_id: str, verdicts: list[ChunkEligibility]) -> bool:
    """🔴 **§3 게이트의 판정 함수** — 이 청크가 **어떤 경로로든** 검색에 걸리나.

    본문이 적격이거나, 표현 중 하나라도 적격이면 참이다.
    **개수를 세지 않고 이것을 센다** — "본문 없음 N개" 는 파싱 비결정성(P-008)으로
    흔들리는 수이고, 여기서 알고 싶은 것은 *"못 찾게 되는 청크가 있나"* 다.
    """
    mine = [v for v in verdicts if v.chunk_id == chunk_id]
    return any(v.indexable for v in mine)
