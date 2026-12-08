"""검색 채점기 매칭 규칙 — `match_evidence` · `_num_in`.

🔴 C-13 `[2026-09-22 실측, 두 번째 코퍼스]` — `_norm` 이 줄바꿈까지 지워 **표 행 경계가 사라졌다.**
행 끝 값 뒤에 다음 행 첫 숫자가 붙어(`…| 20` + `\\n1억…` → `201억…`) 숫자 경계 검사가 실패했고,
검색기가 정답 표를 1위로 가져왔는데도 `not_in_index` 로 찍혔다.

이 파일은 두 가지를 지킨다.
  1. 행 경계(줄바꿈)는 구조 경계다 — 행 끝·행 머리 값이 이웃 행 숫자와 붙지 않는다
  2. 기존 보호 규칙은 그대로다 — 부분 수치 오탐 금지(G-15 계열) · 파서 공백 잡음 흡수(G-01)

코퍼스 문자열을 쓰지 않는다. **같은 구조**의 합성 표로 잰다.
"""
from __future__ import annotations

import pytest

from rag.evaluation.retrieval import _num_in, _norm, _norm_rows, match_evidence
from rag.schema.case import GoldAnchor, GoldEvidence, MatchMode, SourceLocator


def _num(value: str, text: str) -> bool:
    """채점기가 실제로 하는 것과 같은 경로 — `match_evidence` 로 수치 하나를 잰다.
    anchor 는 라벨을 함께 요구하므로 라벨(`구간`)을 행 머리로 붙인다."""
    return match_evidence(_anchor_ev("구간", [value]), "구간 | " + text) == "anchor"


def _anchor_ev(label: str, values: list[str]) -> GoldEvidence:
    return GoldEvidence(
        evidence_id="EV-01", source_document_id="doc", edition="doc",
        locator=SourceLocator(page_start=1, page_end=1), modality="table",
        anchors=[GoldAnchor(label=label or "구간", values=values)],
        match_policy=MatchMode.ANCHOR)


def _span_ev(text: str) -> GoldEvidence:
    return GoldEvidence(
        evidence_id="EV-01", source_document_id="doc", edition="doc",
        locator=SourceLocator(page_start=1, page_end=1), modality="paragraph",
        evidence_text=text, match_policy=MatchMode.SPAN)


# 행이 숫자로 시작하는 표 — 금액 구간·연도·순번 표가 이 모양이다
TABLE = ("구간 | 최대 | 이하 | 이상\n"
         "1억 이상 | 34 | 32 | 20\n"
         "1억 미만 | 38 | 25 | 20\n"
         "5천 미만 | 38 | ? | 31")


# ── 1. C-13 — 행 경계 ─────────────────────────────────────────────────────
def test_row_end_value_not_fused_with_next_row_leading_digit():
    """행 끝 `20` 다음 행이 `1억` 으로 시작해도 `20` 은 20 이다 (C-13 재현)."""
    assert match_evidence(_anchor_ev("1억 이상", ["34", "32", "20"]), TABLE) == "anchor"


def test_row_head_value_not_fused_with_previous_row_trailing_digit():
    """앞 행이 숫자로 끝나도 다음 행 머리 숫자는 따로 읽힌다 — 경계는 양쪽이다."""
    text = "연도 | 값\n2024 | 12\n2025 | 17"
    # Match actual row labels; also test numeric row boundaries directly.
    assert match_evidence(_anchor_ev("2025", ["17"]), text) == "anchor"
    assert match_evidence(_anchor_ev("2024", ["12"]), text) == "anchor"
    assert _num_in("2025", _norm_rows(text))
    assert _num_in("12", _norm_rows(text))


def test_crlf_row_boundary_is_also_a_boundary():
    assert match_evidence(_anchor_ev("1억 이상", ["20"]), TABLE.replace("\n", "\r\n")) == "anchor"


# ── 2. 기존 보호 규칙 — 회귀 금지 ──────────────────────────────────────────
@pytest.mark.parametrize("value,text", [
    ("15", "2015년 조사"),          # 연도 안의 부분 수치
    ("2.9", "고용률 62.9"),          # 소수의 꼬리
    ("62", "고용률 62.9"),            # 소수의 머리 — C-14 · 리뷰 R04 로 고쳤다 (전엔 xfail)
    ("1", "1,700 억"),               # 천 단위 쉼표 수의 머리
    ("700", "1,700 억"),             # 천 단위 쉼표 수의 꼬리
])
def test_partial_number_is_not_a_match(value, text):
    assert not _num(value, text)


@pytest.mark.parametrize("value,text", [
    ("62", "고용률 62."),             # 문장 끝 마침표는 경계다
    ("62", "고용률 62%"),
    ("62.9", "고용률 62.9 로"),       # 소수 자신은 그대로 맞는다
])
def test_decimal_head_fix_keeps_true_matches(value, text):
    assert _num(value, text)


@pytest.mark.parametrize("value,text", [
    ("1,700", "합계 1,700 억"),
    ("62.9", "고용률 62.9 %"),
    ("-0.3", "성장률 -0.3"),
    ("3.14", "값 3. 14"),            # 파서가 소수 안에 공백을 넣었다 (G-01) — 여전히 흡수한다
    ("1700", "합계 1 700"),          # 행 안 공백은 여전히 접는다
])
def test_whitespace_noise_inside_a_row_is_still_absorbed(value, text):
    assert _num(value, text)


def test_space_inside_a_row_does_not_become_a_new_boundary():
    """행 안 공백을 경계로 올리면 `1 700` 의 `700` 이 새로 걸린다 — 그건 수정 범위가 아니다."""
    assert not _num("700", "합계 1 700")


def test_label_and_span_matching_are_unchanged():
    """수치 경계만 바뀐다. 라벨·span 은 여전히 공백·줄바꿈에 무관하다."""
    assert match_evidence(_anchor_ev("1억이상", ["34"]), TABLE) == "anchor"
    quote = "모든 가격대에서 최대 5% 지불 의향이 가장 높음"
    wrapped = "모든 가격대에서 최대 5%\n지불 의향이\n가장 높음"
    assert match_evidence(_span_ev(quote), wrapped) == "span"


def test_norm_itself_is_unchanged():
    """`_norm` 은 span·label 이 쓴다 — 바꾸면 수치 밖 매칭이 전부 흔들린다."""
    assert _norm("a b\nc\td") == "abcd"


def test_num_in_on_already_normalized_text_keeps_old_contract():
    """`_num_in` 을 직접 부르는 쪽(정규화된 텍스트를 넘기는)은 기존 동작을 받는다."""
    assert _num_in("15", "2015") is False
    assert _num_in("34", "|34|") is True
