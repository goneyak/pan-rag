"""층 0.5 — `DocumentProfile`. **파싱하기 전에 이 문서가 무엇인지 잰다.**

🔴 **왜 생겼나 `[실측 2026-09-16]`** — 실제 PDF 를 받고 제일 먼저 한 일이 이것이었다.
쪽수 · text layer 유무 · 빈 쪽 · **북마크 0** · 생성기(한컴). 그리고 **그 진단이 결정을 바꿨다** —
북마크가 없어서 `pdf_outline` 어댑터가 이 문서엔 무용이라는 걸 그때 알았다.
손으로 했고 **기록이 안 남았다.** 다음 문서에서 또 손으로 잰다. 그래서 계약으로 올린다.

`RUNBOOK.md` §1 이 "코퍼스 프로파일" 을 단계로 두고 게이트까지 정했는데
(*"기계용 프로파일이 있다"*) **그 산출물을 만들 코드가 없었다.**

🔴 **파싱을 대신하지 않는다.** 싸고 결정적인 것만 잰다 — 메타데이터 · 쪽수 ·
text layer 유무 · 네이티브 구조. **추정은 담지 않는다**: "스캔본이다" 가 아니라
"텍스트가 없는 쪽이 4/33" 이라고 적는다. 판단은 읽는 쪽이 한다.
"""
from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class DocumentProfile(StrictModel):
    """문서 하나의 관측 사실. **구성을 고르지 않는다 — 재기만 한다.**"""

    document_id: str
    fmt: str                              # pdf | pptx | xlsx | md | html | ...
    size_bytes: int = Field(ge=0)

    # ── 위치 단위 — 이 문서가 무엇으로 세어지나 ──────────────────────────
    unit: str = "page"                    # page | slide | sheet | node | turn
    unit_count: int | None = Field(default=None, ge=0)
    # None = **못 셌다**. 0 = **세었고 없다**. 둘은 다른 사실이다

    # ── 파싱 난이도를 가르는 관측 ────────────────────────────────────────
    has_text_layer: bool | None = None    # None = 확인 못 함
    empty_text_units: int | None = Field(default=None, ge=0)
    # 텍스트가 안 나온 단위 수. 🔴 **"스캔본" 이라고 쓰지 않는다** — 표지·간지도 비어 있다
    has_native_outline: bool | None = None
    # 🔴 **이 한 줄이 어댑터 선택을 가른다.** false 면 `pdf_outline` 이 무용이고
    # 구조를 본문에서 추정해야 한다 (실측: 한컴 변환 PDF 는 북마크가 0 이었다)

    producer: str | None = None           # 무엇이 만들었나. "Hwp 2022" · "Microsoft Word" …
    # 변환 경로가 결함을 예고한다 — 한컴→PDF 는 자간 삽입·글자 반복이 알려져 있다 (C-03)

    language_hint: str | None = None      # 메타데이터가 말하는 것만. 본문 판정은 안 한다
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _empty_not_more_than_total(self) -> DocumentProfile:
        # 빈 단위가 전체보다 많으면 둘 중 하나를 잘못 셌다. 조용히 넘기지 않는다
        if (self.empty_text_units is not None and self.unit_count is not None
                and self.empty_text_units > self.unit_count):
            raise ValueError(
                f"{self.document_id}: 빈 단위 {self.empty_text_units} > 전체 {self.unit_count}")
        return self




class FacetSpec(StrictModel):
    """🔴 **1급 축이 있나** — 같은 대상을 반복 발행하나?

    **없으면 축 필터·축별 배분이 무의미하다** (RUNBOOK §1-a). 코퍼스에 따라 그 둘이
    이득의 큰 몫일 수 있으므로, *"있다/없다"* 를 **값으로** 남긴다.
    ▲ `values` 가 1 이면 **축은 선언돼 있으나 지금 코퍼스에서는 무의미하다** —
    그것도 사실이라 담는다. 숨기면 다음 사람이 축 필터를 붙이고 이득이 없어 의아해한다
    """

    name: str = Field(min_length=1)       # "edition" · "model" · "region" …
    ordered: bool                          # 순서가 있나 (시점은 있다, 제품 모델은 보통 없다)
    values: int = Field(ge=0)              # 서로 다른 값의 개수


class ModalityRatio(StrictModel):
    """modality 비중. 🔴 **분모를 반드시 같이 담는다.**

    RUNBOOK §1-a: *"쪽 / element / 면적 / 토큰 / 청크 중 무엇인가.
    분모가 다른 두 비율을 비교하면 **배수가 틀린다**"* — 실제로 틀린 사례가 FIELD-NOTES 에 있다.
    그래서 `basis` 를 **필수**로 둔다. 비율만 있는 객체는 만들어지지 않는다.
    """

    basis: str = Field(min_length=1)       # page | element | chunk | token | area
    total: int = Field(ge=0)               # 분모의 실제 수 — 비율만 있으면 검산이 안 된다
    counts: dict[str, int] = Field(default_factory=dict)   # {prose: 21, table: 19, ...}

    @property
    def ratio(self) -> dict[str, float]:
        if not self.total:
            return {}
        return {k: v / self.total for k, v in self.counts.items()}

    @model_validator(mode="after")
    def _counts_fit_total(self) -> ModalityRatio:
        s = sum(self.counts.values())
        if s > self.total:
            raise ValueError(f"counts 합 {s} > total {self.total} — 분모를 잘못 잡았다")
        return self


class CorpusProfile(StrictModel):
    """층 1-a — **코퍼스 전체**의 관측 사실 (RUNBOOK §1-a).

    🔴 **`DocumentProfile` 과 묻지 않는다.** 답하는 질문이 다르다 —
    이쪽은 *"코퍼스 전체의 Recipe 골격"* 을, 저쪽은 *"이 문서의 파싱 Recipe"* 를 정한다.

    🔴 **`snapshot_id` 를 든다** — 어느 코퍼스를 잰 것인지 말하지 못하는 프로파일은
    다음 코퍼스에서 조용히 오해된다 (§0 과 같은 이유).
    """

    source_snapshot_id: str | None = None   # None = 층 0 을 안 세웠다. **그 사실도 값이다**
    corpus_version: str | None = None

    document_count: int = Field(ge=0)
    formats: dict[str, int] = Field(default_factory=dict)      # {jpeg: 5}
    # 🔴 **메타데이터가 말하는 것만.** 본문으로 언어를 판정하지 않는다 — 그건 추정이다
    languages: list[str] = Field(default_factory=list)

    facet: FacetSpec | None = None          # None = **축이 없다**
    facet_note: str = Field(default="", max_length=400)
    # 🔴 게이트가 *"축 유무가 **문장으로** 있다"* 를 요구한다. 값만으론 왜 그런지 모른다

    modality: ModalityRatio | None = None   # None = **아직 안 쟀다** (0 과 다르다)
    notes: dict[str, Any] = Field(default_factory=dict)


__all__ = ["DocumentProfile", "CorpusProfile", "FacetSpec", "ModalityRatio"]
