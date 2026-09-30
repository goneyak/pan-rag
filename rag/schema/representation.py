"""층 4.5 — **표현(Representation) sidecar.** RUNBOOK §3.

🔴 **왜 `Chunk` 에 넣지 않나** — `chunk.py` 가 이미 못박아 뒀다:

    ▲ 여기 넣지 않는 것: QA 결과 · 색인 적격성 · 보강 결과 · 실제 임베딩 토큰 수.
      전부 sidecar 다. 청크는 비싸고 드물게 바뀌고, 저것들은 싸고 자주 바뀐다.

**선언만 있고 자리가 없었다** — `sidecar` 라는 말이 코드 전체에 그 한 줄뿐이었다.
그래서 §3 부품을 만들려면 이 파일부터 있어야 한다.

🔴 **`schema/index.py` 의 `IndexedRepresentation` 과 다르다.** 저쪽은 **층 5**,
`vector_ref`·`model_id`·`dim` 이 필수인 **임베딩 후**의 물건이다. 여기는 임베딩 **전**의
*텍스트* 표현이고, `generated`·`generated_by` 를 **층 5 가 여기서 물려받는다.**
두 곳에 같은 사실을 적지 않기 위해 **정본은 여기다.**

RUNBOOK §3 게이트가 재는 것 — *"지어낸 값이 색인에 없다 (구조화 실패 ≠ 값 없음)"*.
그래서 `generated` 가 **필수 표시**이고, 인용이 가리킬 자리(`source_element_ids`)를 같이 든다.
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class RepresentationKind(str, Enum):
    """무엇을 검색 대상으로 만들었나.

    ▲ `schema/index.py` 에 같은 이름의 Enum 이 있다 — 그쪽은 **층 5 가 무엇을 임베딩했나** 다.
    값을 맞춰 두되 **합치지 않는다**: 층 5 는 sparse-only 색인처럼 표현 개념이 없는 경로도
    받아야 해서 수명이 다르다. 🔴 **값을 늘릴 때는 둘 다 늘린다.**
    """

    RAW = "raw"                  # 청크 본문 그대로 — 생성물이 아니다
    DESCRIPTION = "description"  # 도표의 설명문 — **생성물이다** (VLM·파서)
    SUMMARY = "summary"          # 요약 — **생성물이다**
    QUESTION = "question"        # 이 청크가 답할 수 있는 질문 — **생성물이다**
    TITLE = "title"              # 제목·캡션만
    CUSTOM = "custom"


#: 🔴 **정의상 생성물인 것.** 원문인 척하면 근거가 거짓이 된다 (RUNBOOK §3 게이트)
_MUST_BE_GENERATED = (RepresentationKind.DESCRIPTION,
                      RepresentationKind.SUMMARY,
                      RepresentationKind.QUESTION)


class ChunkRepresentation(StrictModel):
    """한 청크의 검색용 표현 하나. **본문과 별도로 산다.**

    한 청크가 표현을 여럿 가질 수 있다 (RUNBOOK §3: multi-representation) —
    원문 / 도표 설명 / 요약. **어느 것을 색인하고 어느 것을 근거로 보여줄지는 다른 결정**이라
    적격성은 `ChunkEligibility` 가 따로 든다.
    """

    chunk_id: str
    representation_id: str        # "<chunk_id>::rep::<kind>" — 청크 안에서 유일
    kind: RepresentationKind
    text: str = Field(min_length=1)
    # 🔴 빈 표현을 만들지 않는다. "만들었는데 검색이 안 된다" 가 가장 찾기 어렵다

    generated: bool = False
    generated_by: str | None = None
    # ★ **누가 지어냈나.** `description_source` 가 그대로 온다 — "vlm/<model>" · "parser".
    # 실측: 박스플롯을 "Two line graphs" 라고 한 파서가 있다. 표시가 없으면
    # 그 문장이 **원문인 척 인용된다**

    source_element_ids: list[str] = Field(default_factory=list)
    # 🔴 **인용이 가리킬 자리.** 생성문이 검색에 걸려도 인용은 **원본 element** 를 가리킨다.
    # 이게 없으면 "검색은 됐는데 문서 어디인지 못 댄다" 가 된다

    enricher_id: str
    enricher_version: str = "1"   # **고치면 올린다** — 안 올리면 옛 캐시에 히트한다
    config_hash: str | None = None

    @model_validator(mode="after")
    def _generated_needs_source(self) -> ChunkRepresentation:
        if self.generated and not self.generated_by:
            raise ValueError(f"{self.representation_id}: 생성물이면 generated_by 를 밝힌다")
        if not self.generated and self.generated_by:
            raise ValueError(f"{self.representation_id}: generated=False 인데 generated_by 가 있다")
        if self.kind in _MUST_BE_GENERATED and not self.generated:
            raise ValueError(f"{self.representation_id}: {self.kind.value} 는 생성물이다")
        return self

    @model_validator(mode="after")
    def _generated_needs_locator(self) -> ChunkRepresentation:
        # 🔴 생성문이 색인에 들어가는데 원본을 못 가리키면 **근거 없는 검색 결과**가 된다
        if self.generated and not self.source_element_ids:
            raise ValueError(
                f"{self.representation_id}: 생성 표현은 인용할 원본(source_element_ids)을 든다")
        return self


class EligibilityOutcome(str, Enum):
    """🔴 **왜 bool 하나로 안 두나** `[실측 2026-09-17]` — `indexable=False` 를 한 수로 세니
    *"규칙으로 일부러 뺀 것"*(머리말·꼬리말 56개)과 *"못 찾게 된 것"*(도표 7개)이 뭉개져
    리포트가 **56개를 손실이라고 불렀다.** 둘은 정반대다: 앞은 설계대로이고 뒤는 결함이다.

    ▲ **사유 문자열을 파싱해서 가르지 않는다** — 문구를 고치는 순간 조용히 죽는다.
    """

    INDEXABLE = "indexable"              # 색인한다
    EXCLUDED_BY_RULE = "excluded_by_rule"  # 규칙으로 뺀다. **설계대로다**
    NO_SEARCH_PATH = "no_search_path"    # 🔴 뺀 게 아니라 **못 찾게 된 것.** 게이트가 잡는다
    ERROR = "error"                      # 🔴 **판정 자체가 실패했다.** 게이트가 잡는다

    # ── 🔴 세 값의 정의를 문장으로 고정한다 (P0-1 · 2026-09-17 사고 재발 방지) ──────
    # `EXCLUDED_BY_RULE` — 검색 가능한 표현이 **존재하는데** 명시적 정책으로 **의도적으로**
    #   제외했다. **손실이 아니다.** 게이트를 통과한다.
    # `NO_SEARCH_PATH` — 원천 정보는 있을 수 있으나 **현재 파이프라인이 검색 가능한 표현을
    #   만들지 못한다.** 의도적 제외가 아니라 **capability gap** 이다. 게이트가 실패한다.
    # `ERROR` — 적격성 판단을 **정상적으로 완료하지 못했다.**
    #   🔴 **`EXCLUDED_BY_RULE`·`NO_SEARCH_PATH` 로 downgrade 하지 않는다** —
    #   그러면 판정기가 터진 것이 *"설계대로 뺐다"* 로 덮인다 (P-059 에서 같은 실수를 잡았다).
    #   ▲ `reason_code` taxonomy 는 **의도적으로 안 만들었다** — `outcome` 이 이미 기계 판정이다.
    #   운영에서 반복되는 error 가 보이면 그때 안정된 코드를 도입한다 (설계 §11)


class ChunkEligibility(StrictModel):
    """색인 적격성 — **무엇을 검색 대상에 넣나.** 축 ⑥.

    🔴 **청킹에서 거르지 않는 이유가 이것이다** (P-014). 청크는 비싸고 드물게 바뀌는데
    적격성은 싸고 자주 바뀐다 — 실험 변수다. 청크를 지워버리면 되돌려 비교할 수 없다.
    """

    chunk_id: str
    representation_id: str | None = None
    # None = 청크 본문(`content`) 자체에 대한 판정. 값이 있으면 그 표현에 대한 판정

    outcome: EligibilityOutcome
    reason: str = Field(min_length=1)
    # 🔴 **사유를 필수로 둔다.** `indexable=False` 만 남으면 다음 사람이
    # "버그인가 규칙인가" 를 알 수 없고, 그러면 규칙을 못 고친다

    eligibility_id: str
    eligibility_version: str = "1"

    @property
    def indexable(self) -> bool:
        return self.outcome is EligibilityOutcome.INDEXABLE
