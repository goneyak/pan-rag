"""층 7-a — `GoldenCase`. 골든셋 **문항 하나**의 계약.

세 책임을 섞지 않는 것이 이 파일의 전부다.

    schema (여기)   "골든 케이스가 **무엇인가**"        — 구조 불변식
    loader          "지금 평가에 **써도 되는가**"        — status/split 관문
    corpus policy   "이 문서에서 evidence 가 **충분히 강한가**" — 길이·유일성·어휘

그래서 여기는 `no_answer` 도 `chart_only` 도 `hard` 도 모른다. 그건 전부
코퍼스 어휘(`corpus/type_catalog.yaml`)이고, framework 가 그 말을 알면
두 번째 코퍼스(계층형 계약·규정 또는 대화형 — PLAN §5)에서 스키마가 깨진다.

**골든셋은 leaderboard 가 아니라 진단·회귀 장치다.** 집계 지표와 유형별 수치는
기술통계이고, Recipe 채택 근거는 case 단위 evidence · paired fix/regression ·
식별된 실패 유형이다 (`knowledge/golden-set-framework.md`).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import FacetedModel, StrictModel


class CaseStatus(str, Enum):
    """문항의 **주석(annotation) 성숙도**. 정답 출처(provenance)와는 다른 축이다.

    `[실측]` 이 코퍼스 60문항이 `verified` 35 / `revised` 3 / `draft` 2 인데,
    그중 **원본 대조 기록이 있는 것은 20건뿐**이었다. 라벨만 보고 평가에 넣으면
    나머지 24건은 정답이 어디서 왔는지 모르는 채로 점수에 섞인다.

    > `status` 는 annotation maturity 를 나타내며 evidence provenance 가 아니다.
    > **원본 대조가 기록된 문항만 `approved` 가 된다** (`verification` 불변식).
    """

    DRAFT = "draft"            # 작성 중. 채점 근거가 아직 안 붙었을 수 있다
    REVIEWED = "reviewed"      # 문항 자체는 검토됨. **원본 대조는 아직**
    APPROVED = "approved"      # 원본 대조 완료 — 이것만 평가에 들어간다 (loader 가 막는다)
    RETIRED = "retired"        # 수명이 끝난 문항.
    #                            ⚠️ **지금 트리거가 없다.** framework ⑩ 의 시한부 문항이
    #                            대상인데, 현 60문항은 전부 `edition` 이 박혀 있어 해당 없음.
    #                            트리거를 정하기 전까지 아무도 이 값을 쓰지 않는다 —
    #                            의미를 지어내지 말 것.


class CaseSplit(str, Enum):
    """dev / heldout. **파일 두 개로 가르지 않는다.**

    framework ⑨ 원문 — *"파일 두 개로만 가르면 경로를 바꿔 읽는 것으로 우회되고
    그 우회가 기록에 안 남는다"*. 그래서 split 을 **필수 필드**로 올린다.
    봉인 해제 자체는 막을 수 없다. 막는 것보다 **몇 번 깼는지 아는 것**이 목적이고,
    그 카운팅은 loader 의 책임이다 (여기가 아니다).
    """

    DEV = "dev"
    HELDOUT = "heldout"
    #: 🔴 **개발 중 반복 관측된 문항** (P-070 · 2026-09-29). 회귀 기준으로 계속 쓴다 — 매 변경마다.
    #: These cases have been repeatedly observed during development and must not be interpreted as
    #: held-out evidence. `dev` 로 읽을 때 같이 들어오고, 결과에는 따로 표시된다. heldout 은 새로 만든다
    FROZEN_REGRESSION = "frozen_regression"


class MatchMode(str, Enum):
    """이 evidence 를 **무엇으로 판정하는가.**

    span 과 anchor 는 상하 관계(level)가 **아니다** — 성격이 다른 판정 방식이다.

        span    원문 문자열/구간을 회수했는가
        anchor  특정 수치·행·키를 만족하는가

    그래서 `L1~L4` 같은 층위가 아니라 **policy** 로 표현한다. 같은 `rank=2` 라도
    span 으로 맞춘 것과 anchor 로 맞춘 것은 의미가 다르고, 결과에 `matched_by` 를
    남기지 않으면 A/B 비교에서 그 차이가 묻힌다.
    """

    SPAN = "span"
    ANCHOR = "anchor"
    SPAN_AND_ANCHOR = "span_and_anchor"    # 둘 다 만족해야 PASS
    SPAN_OR_ANCHOR = "span_or_anchor"      # 둘 중 하나. ⚠️ 관대한 쪽으로 자동 선택된다 —
    #                                        결과에 `matched_by` 를 반드시 남긴다


class SourceLocator(StrictModel):
    """원문 안에서 이 근거가 **어디에 있는가.**

    **page 를 필수로 두지 않는다.** 두 번째 코퍼스가 대화형이면 page 가 없다
    (PLAN §5: 계층형 계약·규정 **또는 대화형**). 그때 `external_ref="turn:184-191"`
    같은 식으로 확장한다.

    포맷 검증은 여기가 아니라 **corpus policy** 의 일이다. schema 는
    "최소 하나는 있다" 까지만 강제한다 — 그 이상을 알면 코퍼스에 종속된다.

    **`unit` 이 생겼다 (P-064 · 3b).** 전에는 `page_start` 가 무슨 단위의 순번인지 몰랐다.
    ▲ 위치 필수는 **유지**한다 — P-064 가 위치 없음을 허용한 것은 *파서가 만든 element* 이고,
    사람이 쓴 정답 근거는 위치가 있어야 원본 대조와 채점이 된다. 이 비대칭은 의도다.
    """

    # 🔴 **기본값 없음.** 새 코드는 단위를 밝힌다. unit 이 없는 옛 골든 JSON 만
    # 아래 `_legacy_unit` 이 "page" 로 읽는다 — 옛 골든은 전부 쪽 기반으로 만들어졌고,
    # 골든 사본은 재복사 금지라 파일을 고쳐 쓸 수 없다(HANDOFF 함정). 새 코드가 이 경로에
    # 기대지 않는 것은 `test_locator_contract.py` 가 소스를 읽어 대조한다
    unit: str = Field(min_length=1)
    page_start: int | None = None
    page_end: int | None = None
    external_ref: str | None = None        # 코퍼스별 자유 형식. 예: "turn:184-191", "clause:3.2"

    @model_validator(mode="before")
    @classmethod
    def _legacy_unit(cls, data: Any) -> Any:
        # **읽기 호환 전용.** unit 키가 아예 없는 dict 만 채운다 — 값이 None·"" 이면 채우지 않고
        # 아래 검증에서 터지게 둔다(누군가 단위를 비운 것이지 옛 파일이 아니다)
        if isinstance(data, dict) and "unit" not in data:
            return {**data, "unit": "page"}
        return data

    @model_validator(mode="after")
    def _at_least_one(self) -> SourceLocator:
        # 셋 다 비면 "원문 어디인지 모르는 근거" 가 통과한다. 그건 근거가 아니다.
        if self.page_start is None and self.page_end is None and not (self.external_ref or "").strip():
            raise ValueError("SourceLocator: page_start · page_end · external_ref 중 최소 하나가 필요하다")
        if self.page_start is not None and self.page_end is not None and self.page_start > self.page_end:
            raise ValueError(f"SourceLocator: page_start({self.page_start}) > page_end({self.page_end})")
        return self


class GoldAnchor(StrictModel):
    """수치·행·키 단위의 판정 근거. 원문 표기 그대로 둔다.

    `[실측]` 현 코퍼스는 60문항 중 56건이 anchor 를 갖고, 필드가 전 건 동일하다.
    """

    label: str                             # 무엇의 값인가. 예: "경상수지"
    values: list[str] = Field(default_factory=list)   # 원문 표기 그대로. "1,700" 의 쉼표를 지우지 않는다
    row_unique: bool | None = None         # 이 label 의 행이 문서 안에서 유일한가.
    #                                        유일하지 않으면 우연 일치가 난다 (corpus policy 가 본다)
    n_units: int | None = None             # 이 anchor 를 만족하려면 몇 개 값이 맞아야 하나

    @model_validator(mode="after")
    def _label_not_blank(self) -> GoldAnchor:
        if not self.label.strip():
            raise ValueError("GoldAnchor.label 이 비었다")
        return self


class GoldEvidence(FacetedModel):
    """정답의 근거 **하나**. 원문 층에 박는다 — 그래야 청킹을 바꿔도 살아남는다.

    **하나의 evidence 는 하나의 modality 만 갖는다.** 본문과 표 양쪽에 정답이 있으면
    evidence 두 개로 쪼갠다. `[실측]` V05 가 정확히 그 모양이었다 —
    `span_loc = 2025-08 p.8 text` 와 `anchor = 2025-08 p.11 table` 이 한 문항에
    병렬로 눌려 있었다. 어긋난 데이터가 아니라 **쪼개지지 않은 근거 두 개**였다.
    """

    evidence_id: str                       # case 내부에서 유일. paired 비교가 이 id 로 짝을 짓는다
    source_document_id: str
    edition: str | None = None             # 판본 코드. 예: "2026-02".
    #                                        framework ⑩ — 판본을 박아두면 개정본이 와도 문항이 산다
    locator: SourceLocator
    modality: str                          # **REQUIRED.** 원문 근거가 어느 양식에 있나

    # ⚠️ `modality` 는 `rag.schema.element.Lane` 과 **다른 것이다.**
    #
    #     GoldEvidence.modality   원문 정답 근거의 양식        — gold 쪽. 변하지 않는다
    #     RetrievedChunk / Lane   그 청크가 탄 처리 경로        — system 쪽. 구성마다 변한다
    #
    # figure 를 OCR 해서 prose lane 으로 색인해도 gold 의 modality 는 그대로 `figure` 다.
    # 그래야 "검색이 표·그림을 상위에 올린다" 같은 진단이 성립한다 — retrieved lane 과
    # gold modality 를 대조해야 나오는 판정이기 때문이다.
    #
    # 값을 enum 으로 못박지 않는 이유도 실측이다: 현 코퍼스의 modality 는
    # `text 23 · footnote 7 · figure 4 · table 1` 인데 **`Lane` 에는 footnote 가 없고**
    # `text` 는 `prose` 로 이름이 다르다. 허용 목록은 corpus catalog 가 검증한다.

    evidence_text: str | None = None       # 원문 문자열. `match_policy` 가 span 을 요구하면 필수
    anchors: list[GoldAnchor] = Field(default_factory=list)
    match_policy: MatchMode

    # ── 아래 둘은 **파생 캐시다. 판정 근거가 아니다.** ──────────────────────────
    # 우리 파서 산출물의 id 라서 파서를 바꾸면 전부 죽는다(`rag/parsers/` 정식화 대기 중).
    # 더 나쁜 것은 framework ⑧ 위반 — 골든셋이 시스템 출력을 참조하면 그 순간
    # 정확도 검사가 아니라 회귀 검사가 된다. **없어도 평가가 돌아야 한다.**
    element_ids: list[str] = Field(default_factory=list)
    section_path: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _policy_has_its_material(self) -> GoldEvidence:
        if not self.evidence_id.strip():
            raise ValueError("GoldEvidence.evidence_id 가 비었다")
        if not self.modality.strip():
            raise ValueError(f"[{self.evidence_id}] modality 가 비었다 — REQUIRED")

        has_span = bool((self.evidence_text or "").strip())
        has_anchor = bool(self.anchors)

        # 선언한 판정 방식에 재료가 없으면, 그 evidence 는 영원히 FAIL 로 채점된다.
        # 그건 "못 찾았다" 가 아니라 "잴 수 없다" 이고, 둘이 섞이면 진단이 무의미해진다.
        if self.match_policy in (MatchMode.SPAN, MatchMode.SPAN_AND_ANCHOR) and not has_span:
            raise ValueError(f"[{self.evidence_id}] match_policy={self.match_policy.value} 인데 evidence_text 가 없다")
        if self.match_policy in (MatchMode.ANCHOR, MatchMode.SPAN_AND_ANCHOR) and not has_anchor:
            raise ValueError(f"[{self.evidence_id}] match_policy={self.match_policy.value} 인데 anchors 가 없다")
        if self.match_policy is MatchMode.SPAN_OR_ANCHOR and not (has_span or has_anchor):
            raise ValueError(f"[{self.evidence_id}] match_policy=span_or_anchor 인데 둘 다 없다")
        return self


class VerificationRecord(StrictModel):
    """정답을 **원본과 대조했다는 기록.**

    framework ⑧ — *"정답 출처가 시스템 자신이면 회귀 검사이지 정확도 검사가 아니다."*
    문자열 `source` 에 관례로 적으면 기계가 못 읽는다. 그래서 구조로 올린다.
    """

    against_original: bool                 # 원본 문서를 열어서 대조했나
    verified_by: str | None = None
    verified_at: datetime | None = None
    note: str | None = None


class GoldenCase(StrictModel):
    """골든셋 문항 하나.

    **framework 가 알아야 할 것만 필드로 둔다.** `type` 이 `chart_only` 인지
    `clause_reference` 인지는 코퍼스 어휘이고, 이 클래스는 그 말의 뜻을 모른다.
    """

    case_id: str
    query: str
    type: str                              # **자유 문자열.** enum 으로 못박으면 두 번째 코퍼스에서 깨진다.
    #                                        허용 목록은 corpus type catalog 가 검증한다
    answerable: bool                       # **정본.** `type="no_answer"` 는 코퍼스 어휘일 뿐이다.
    #                                        `[실측]` 둘이 어긋난 문항이 3건 있었다(V15·Q50·V18) —
    #                                        그 교차 검증도 corpus catalog 의 `expected_answerable` 이 한다
    split: CaseSplit
    status: CaseStatus
    verification: VerificationRecord | None = None

    expected_answer: str | None = None     # 정답 텍스트. **지금 scorer 는 안 읽는다.**
    #                                        그래도 보존하는 이유는 문항의 수명이다 —
    #                                        retrieval 다음은 generation 평가이고, 그때 같은 문항을
    #                                        gold 로 다시 쓴다. 지금 자리를 안 두면 마이그레이션에서
    #                                        조용히 사라지고 60문항을 다시 읽어야 한다
    intent: str | None = None              # **이 문항이 무엇을 재려고 존재하는가.** note 가 아니다.
    #                                        예: "요약표와 본문 어느 쪽을 회수해도 같은 값이 나오는가"
    #                                        `type` 과 다른 정보다 — type 은 분류, intent 는 목적

    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    judge_criteria: str | None = None      # 채점이 애매해지는 조건을 미리 박아둔다 (framework ②)
    diagnostic_tags: list[str] = Field(default_factory=list)   # corpus-specific 자유 태그.
    #                                        `difficulty:hard` 처럼 `prefix:value` 를 쓰면 집계가 쉽다.
    #                                        난이도는 코퍼스마다 기준이 달라 범용 필드일 이유가 없다
    notes: str | None = None

    extra: dict[str, Any] = Field(default_factory=dict)   # 코퍼스가 들고 있어야 하는 나머지.
    #                                        **여기에 판정에 쓰이는 값을 넣지 않는다** — 넣는 순간
    #                                        계약 밖에서 채점이 갈린다

    @model_validator(mode="after")
    def _invariants(self) -> GoldenCase:
        if not self.case_id.strip():
            raise ValueError("GoldenCase.case_id 가 비었다")
        if not self.query.strip():
            raise ValueError(f"[{self.case_id}] query 가 비었다")
        if not self.type.strip():
            raise ValueError(f"[{self.case_id}] type 이 비었다")

        # evidence_id 는 case 안에서 유일해야 한다.
        # 겹치면 paired 비교(`evidence_transition`)가 틀린 짝을 만든다 — 조용히 틀린다
        ids = [e.evidence_id for e in self.gold_evidence]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"[{self.case_id}] evidence_id 중복: {sorted(dup)}")

        # 답이 없는 문항이 근거를 들고 있으면 모순이다.
        # `no_answer` 를 제대로 재려면 "근거가 없어야 정답" 이기 때문이다
        if not self.answerable and self.gold_evidence:
            raise ValueError(f"[{self.case_id}] answerable=False 인데 gold_evidence 가 {len(self.gold_evidence)}개 있다")

        # 아래 둘은 **approved 에만** 건다. draft/reviewed 는 아직 채워지는 중이고,
        # 거기에 같은 문턱을 걸면 미완성 문항을 파일에 담아둘 수조차 없다
        if self.status is CaseStatus.APPROVED:
            if self.answerable and not self.gold_evidence:
                raise ValueError(f"[{self.case_id}] approved · answerable 인데 gold_evidence 가 없다")
            v = self.verification
            if v is None or not v.against_original or not (v.verified_by or "").strip():
                raise ValueError(
                    f"[{self.case_id}] approved 이려면 원본 대조 기록이 필요하다 "
                    f"(verification.against_original=True · verified_by 존재). "
                    f"status 는 annotation maturity 이지 evidence provenance 가 아니다"
                )
        return self
