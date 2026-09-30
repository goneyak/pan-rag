"""표현 + 적격성 → `IndexCandidate` (P0-1 Phase 1).

🔴 **이 모듈이 색인 입력의 유일한 문이다.** `INDEXABLE` 판정을 받은 표현만 나간다.

**회계식이 이 모듈의 인수조건이다** (설계 §13):

```
representations = indexable + excluded_by_rule + no_search_path + eligibility_error
indexable       = index_candidates
```

▲ **수치가 안 바뀌는 것을 배선의 증거로 읽지 않는다** — 이 코퍼스는 figure 7개가 전부
본문을 가져서 전후가 같게 나오는 게 정상이다. 보증은 **회계식과 회귀 테스트**뿐이고,
실효는 빈 figure 가 많은 코퍼스에서 확인된다 (설계 §16).
"""
from __future__ import annotations

from typing import Any

from rag.schema.index_candidate import (IndexCandidate, candidate_id_for,
                                        content_sha256)
from rag.schema.representation import (ChunkEligibility, ChunkRepresentation,
                                       EligibilityOutcome, RepresentationKind)


class CandidateContractError(ValueError):
    """🔴 **조용한 기본값으로 메우지 않는다.** 회계가 깨지면 멈춘다."""


def raw_representation(chunk: Any, *, enricher_id: str = "raw_body",
                       enricher_version: str = "1") -> ChunkRepresentation:
    """청크 본문을 `kind=raw` 표현으로 감싼다.

    🔴 **본문을 특례로 두지 않는 이유가 이것이다** — 특례를 남기면 *"표현을 거치지 않는
    경로"* 가 살아 있고, 그게 지금 고치는 결함(색인이 적격성을 안 본다)이다.
    Phase 1 은 **기존 1:1 경로를 새 계약으로 감싸는 것**이고 수치를 바꾸지 않는다.

    ▲ `content` 를 쓴다(`content_raw` 아님) — 지금 색인에 들어가는 것이 `content` 다.
    **바꾸면 그건 Phase 1 이 아니다.**
    """
    return ChunkRepresentation(
        chunk_id=chunk.chunk_id,
        representation_id=f"{chunk.chunk_id}::rep::{RepresentationKind.RAW.value}",
        kind=RepresentationKind.RAW,
        text=chunk.content,
        generated=False,
        source_element_ids=list(chunk.lineage.element_ids),
        enricher_id=enricher_id,
        enricher_version=enricher_version,
    )


def _source_kind(rep: ChunkRepresentation) -> str:
    # `generated` 에서 **파생시킨다** — 손으로 다시 정하면 두 값이 갈린다
    return "generated" if rep.generated else "source"


def build_candidates(
    representations: list[ChunkRepresentation],
    verdicts: list[ChunkEligibility],
    *,
    locator_refs: dict[str, list[str]] | None = None,
    metadata: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[IndexCandidate], dict[str, int]]:
    """`INDEXABLE` 표현만 candidate 로 만든다. 회계를 같이 돌려준다.

    🔴 **판정 없는 표현은 색인 불가다** (fail-closed) — 판정이 없으면 `CandidateContractError`.
    *"판정을 빠뜨렸다"* 를 *"적격하다"* 로 읽으면 P0-1 이 아무것도 막지 못한다.
    """
    locator_refs = locator_refs or {}
    metadata = metadata or {}

    # 표현별 판정. 🔴 `representation_id is None` 인 판정은 **청크 본문 판정**이라
    # 표현 판정으로 쓰지 않는다 — 둘을 섞으면 회계가 이중으로 센다
    by_rep: dict[str, ChunkEligibility] = {}
    for v in verdicts:
        if v.representation_id is None:
            continue
        if v.representation_id in by_rep:
            raise CandidateContractError(
                f"{v.representation_id}: 판정이 둘이다 — 어느 것이 정본인지 정해야 한다")
        by_rep[v.representation_id] = v

    tally = {o.value: 0 for o in EligibilityOutcome}
    out: list[IndexCandidate] = []
    for rep in representations:
        v = by_rep.get(rep.representation_id)
        if v is None:
            raise CandidateContractError(
                f"{rep.representation_id}: 적격성 판정이 없다 — **판정 없이 색인하지 않는다.** "
                "이 표현을 판정하는 정책을 먼저 돌린다")
        tally[v.outcome.value] += 1
        if v.outcome is not EligibilityOutcome.INDEXABLE:
            continue
        h = content_sha256(rep.text)
        out.append(IndexCandidate(
            candidate_id=candidate_id_for(rep.chunk_id, rep.representation_id,
                                          rep.enricher_version, h),
            chunk_id=rep.chunk_id,
            representation_id=rep.representation_id,
            representation_kind=rep.kind.value,
            content=rep.text,
            source_kind=_source_kind(rep),
            source_element_ids=list(rep.source_element_ids),
            locator_refs=list(locator_refs.get(rep.representation_id, [])),
            metadata=dict(metadata.get(rep.representation_id, {})),
            representation_version=rep.enricher_version,
            content_sha256=h,
            eligibility_id=v.eligibility_id,
            eligibility_version=v.eligibility_version,
        ))

    counts = {"representations": len(representations), "candidates": len(out), **tally}
    assert_conservation(counts)
    return out, counts


def assert_conservation(counts: dict[str, int]) -> None:
    """🔴 회계식이 깨지면 **멈춘다.**

    이게 있으면 *"266개였는데 왜 색인엔 194개뿐이지"* 에
    `71 no_search_path · 1 backend reject · 194 indexed` 로 답할 수 있다.
    ⇒ **분모가 어디서 줄었는지 못 대는 상태를 없애는 것**이 P0-1 의 실질이다.
    """
    total = sum(counts[o.value] for o in EligibilityOutcome)
    if total != counts["representations"]:
        raise CandidateContractError(
            f"판정 합 {total} ≠ 표현 {counts['representations']} — 판정이 빠졌거나 이중으로 셌다")
    if counts[EligibilityOutcome.INDEXABLE.value] != counts["candidates"]:
        raise CandidateContractError(
            f"indexable {counts[EligibilityOutcome.INDEXABLE.value]} ≠ "
            f"candidate {counts['candidates']} — **1:1 이어야 한다**")
