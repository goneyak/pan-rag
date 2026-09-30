"""**Parsing QA 게이트** — `parser status = ok` 와 `parsing QA = pass` 를 가른다.

🔴 **왜 두 층인가 — `[09-21 실측]`.**
74건을 정정한 전/후로 구조 지표가 거의 안 움직였다:
`pages 5=5 · blocks 90=90 · empty 19=19 · tables 0=0`, 글자 수만 +5%.
**구조 게이트만으로는 원본 레인을 통과시킨다.** 라벨이 틀린 표는 숫자가 맞아서
어떤 구조 검사도 통과하기 때문이다.

    Structural QA   파서가 **터졌나** — 빈 페이지·element 소실·중복
    Fidelity QA     파서가 **틀렸나** — 원본 이미지에만 근거가 있는 문항이 해결되나

**둘은 다른 것을 잰다. 하나로 합치면 무엇을 검증했는지가 흐려진다.**

## 합격선은 여기 있고 계측기에는 없다

`parser_fidelity.py` 는 `해결 5/6` 이라는 **사실**만 돌려준다.
*"몇이면 통과인가"* 는 **그 코퍼스의 기준**이라 호출자가 준다.
🔴 **`5/6` 을 범용 규칙으로 박지 않는다** — 지금 그것은
*"모든 미래 파서는 5/6 이면 합격"* 이 아니라 **회귀 인수조건**이다:

    원본 레인(R2)  해결 0/6  → FAIL
    정정 레인(R3)  해결 5/6  → PASS

**게이트가 이 둘을 구별하지 못하면 게이트가 아니다.** 새 문서에서 다른 의미 오류가
발견되면 충실도셋을 늘리고 판을 올린다 — 기준이 아니라 **집합**이 자란다.

## 🔴 "case 가 검증됐나" 와 "파서가 case 를 해결하나" 를 섞지 않는다

충실도셋 자체가 아직 미검증이면 그건 **별개의 차단 사유**다. 섞으면
*"파서가 좋다"* 와 *"아직 못 잰다"* 가 같은 `PASS` 로 나온다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from rag.evaluation.parser_fidelity import ParserFidelityReport


class QAVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    #: 🔴 **통과가 아니다.** 잴 수 없었다는 사실을 통과로 읽으면 게이트가 거짓말을 한다
    NOT_MEASURED = "not_measured"


@dataclass(frozen=True)
class GateResult:
    gate: str
    verdict: QAVerdict
    checked: tuple[str, ...] = ()
    not_checked: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()
    stats: dict = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.verdict is not QAVerdict.PASS


# ── 구조 게이트 ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StructuralCriterion:
    """파서가 **터졌나**. 기본값을 두지 않는다 — 코퍼스가 정한다."""

    min_pages: int
    min_elements: int
    max_empty_ratio: float
    max_duplicate_ratio: float


def check_structural(units: list[dict], criterion: StructuralCriterion) -> GateResult:
    """▲ **이 게이트는 의미 오류를 못 잡는다.** 그 사실을 `not_checked` 에 적는다."""
    # "쪽" 이 아니라 **그릇** 수다 (P-064 · 3e) — 쪽 없는 문서(HTML·MD)는 `(doc, unit, None)` 하나로
    # 센다. 이름(`pages`·`min_pages`)은 코퍼스 선언(`parsing-qa.json`)이 읽으므로 그대로 둔다.
    # unit 이 없는 옛 행은 page 로 읽는다 — PDF 결과는 전과 같다
    pages = {(u.get("doc_id"), u.get("unit") or "page", u.get("page")) for u in units}
    texts = [(u.get("text") or "") for u in units]
    empty = sum(1 for t in texts if not t.strip())
    n = len(units) or 1
    dup = n - len({t for t in texts if t.strip()}) - empty
    stats = {"pages": len(pages), "elements": len(units),
             "empty": empty, "empty_ratio": round(empty / n, 4),
             "duplicate": max(dup, 0), "duplicate_ratio": round(max(dup, 0) / n, 4)}

    bad: list[str] = []
    if len(pages) < criterion.min_pages:
        bad.append(f"소스 단위 {len(pages)} < 최소 {criterion.min_pages} — 파싱이 통째로 빠졌다")
    if len(units) < criterion.min_elements:
        bad.append(f"element {len(units)} < 최소 {criterion.min_elements} — 소실 의심")
    if stats["empty_ratio"] > criterion.max_empty_ratio:
        bad.append(f"빈 element 비율 {stats['empty_ratio']:.0%} > "
                   f"{criterion.max_empty_ratio:.0%}")
    if stats["duplicate_ratio"] > criterion.max_duplicate_ratio:
        bad.append(f"중복 비율 {stats['duplicate_ratio']:.0%} > "
                   f"{criterion.max_duplicate_ratio:.0%} — 같은 내용이 여러 번 떠졌다")

    return GateResult(
        gate="structural",
        verdict=QAVerdict.FAIL if bad else QAVerdict.PASS,
        checked=("소스 단위 수", "element 수", "빈 element 비율", "중복 비율"),
        not_checked=(
            "🔴 **라벨·값 대응** — 표의 숫자가 맞고 라벨이 틀린 경우. **이 게이트는 못 본다**",
            "🔴 bbox 좌표 — 이 코퍼스 파싱본에 없다. **없는 것이 아니라 안 본 것이다**",
            "figure 설명 커버리지 — 판정 기준을 아직 안 정했다",
        ),
        findings=tuple(bad), stats=stats)


# ── 충실도 게이트 ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FidelityCriterion:
    """파서가 **틀렸나**. 기본값이 하나도 없다 — 코퍼스 정책이 선언한다."""

    min_resolved: int
    #: 🔴 **집합이 몇 건이어야 하나.** 충실도셋이 조용히 줄면 `해결 n/n` 이 쉬워진다 —
    #: 분모가 바뀐 것을 통과로 읽지 않기 위해 **크기를 정책에 박는다**
    total_expected: int
    #: 충실도셋이 검토를 받았나. `False` 면 판정 자체를 안 한다 (아래 참조).
    #: **정책이 요구 성숙도를 말하고 데이터가 실제 성숙도를 말한다** — 이 값은 그 대조 결과다
    cases_verified: bool


def check_fidelity(report: ParserFidelityReport,
                   criterion: FidelityCriterion) -> GateResult:
    """🔴 **미검증 문항으로는 판정하지 않는다.**

    *"파서가 좋다"* 와 *"아직 못 잰다"* 를 같은 `PASS` 로 내면 게이트가 거짓말을 한다.
    그래서 `NOT_MEASURED` 라는 **세 번째 값**이 있다.
    """
    stats = {"resolved": report.resolved, "total": report.total,
             "min_resolved": criterion.min_resolved,
             "total_expected": criterion.total_expected,
             "unresolved": [r.item_id for r in report.unresolved],
             "row_collisions": [r.item_id for r in report.row_collisions],
             "row_unique_unchecked": [r.item_id for r in report.unchecked],
             "cases_verified": criterion.cases_verified}

    not_checked = [
        "🔴 충실도셋에 **없는** 의미 오류 — 집합이 자라야 잡힌다. 지금은 회귀 집합이다",
        "원본 이미지 ↔ 문항의 대응 — **사람이 한 것**이고 여기서 다시 안 잰다",
    ]
    if report.unchecked:
        not_checked.insert(0, f"🔴 행 유일성 **미검사** {len(report.unchecked)}건 "
                              "— 평문 레인이라 못 쟀다. 통과가 아니다")

    if not criterion.cases_verified:
        return GateResult(
            gate="fidelity", verdict=QAVerdict.NOT_MEASURED,
            checked=("근거 해결 수",), not_checked=tuple(not_checked),
            findings=("🔴 충실도셋이 **검토를 안 받았다** — 이 집합으로는 파서를 판정하지 않는다. "
                      "*'case 가 검증됐나'* 와 *'파서가 case 를 해결하나'* 는 다른 질문이다",),
            stats=stats)

    bad = []
    if report.total != criterion.total_expected:
        # 🔴 **분모가 바뀐 것을 통과로 읽지 않는다.** 집합이 줄면 비율은 좋아진다
        bad.append(f"충실도셋 크기가 {report.total} 인데 정책은 {criterion.total_expected} 이다 "
                   f"— 집합이 바뀌었으면 **정책도 같이 올린다**")
    if report.resolved < criterion.min_resolved:
        bad.append(f"해결 {report.resolved}/{report.total} < 기준 {criterion.min_resolved} "
                   f"— 못 푼 것: {', '.join(r.item_id for r in report.unresolved)}")
    for r in report.row_collisions:
        bad.append(f"{r.item_id} 행이 유일하지 않다 — '{r.collides_with}' 행도 만족한다")

    return GateResult(
        gate="fidelity",
        verdict=QAVerdict.FAIL if bad else QAVerdict.PASS,
        checked=("근거 해결 수", "행 유일성"),
        not_checked=tuple(not_checked), findings=tuple(bad), stats=stats)


def check_parsing_qa(units: list[dict], report: ParserFidelityReport, *,
                     structural: StructuralCriterion,
                     fidelity: FidelityCriterion) -> tuple[QAVerdict, list[GateResult]]:
    """두 층을 나란히 돌린다. **한쪽만 통과한 것을 통과로 읽지 않는다.**

    🔴 순서가 있다 — 구조가 터졌으면 충실도 숫자는 **의미가 없다**(조각이 없으니 당연히 0).
    그래도 **둘 다 돌려서 보여준다**. 구조에서 멈추면 *"그래서 충실도는?"* 을 못 답한다.
    """
    rs = [check_structural(units, structural), check_fidelity(report, fidelity)]
    if any(r.verdict is QAVerdict.FAIL for r in rs):
        return QAVerdict.FAIL, rs
    if any(r.verdict is QAVerdict.NOT_MEASURED for r in rs):
        return QAVerdict.NOT_MEASURED, rs
    return QAVerdict.PASS, rs


# ── 정책 선언 ─────────────────────────────────────────────────────────────

class QAPolicyError(ValueError):
    """정책이 없거나 불완전하다. 🔴 **조용한 기본값으로 메우지 않는다.**"""


def load_qa_policy(path) -> tuple[StructuralCriterion, FidelityCriterion, str]:
    """코퍼스의 **acceptance policy** 를 읽는다.

    🔴 **`corpus-profile.json` 에 두지 않는다.** 프로필은 *관측된 사실*이고
    (*"텍스트 없는 페이지가 4/33 이다"*), 여기는 *정책*이다
    (*"6건 중 최소 5건 해결해야 한다"*). 프로필이 합격선을 갖기 시작하면
    **프로필이 더는 프로필이 아니다** — 측정값과 통과 기준의 출처가 꼬인다.

    돌려주는 셋째 값은 `min_case_status` — *"어느 성숙도 이상이면 이 집합으로 판정하나"*.
    실제 성숙도는 **데이터가 말한다**. 이 함수는 요구만 읽는다.
    """
    import json
    from pathlib import Path as _P

    p = _P(path)
    if not p.is_file():
        raise QAPolicyError(f"Parsing QA 정책이 없다 — {p}. "
                            "합격선은 코퍼스가 선언한다. 여기서 기본값을 만들지 않는다")
    raw = json.loads(p.read_text(encoding="utf-8"))
    try:
        st, fd = raw["structural"], raw["fidelity"]
        structural = StructuralCriterion(
            min_pages=int(st["min_pages"]), min_elements=int(st["min_elements"]),
            max_empty_ratio=float(st["max_empty_ratio"]),
            max_duplicate_ratio=float(st["max_duplicate_ratio"]))
        fidelity_args = dict(min_resolved=int(fd["min_resolved"]),
                             total_expected=int(fd["total_expected"]))
        min_case_status = str(fd["min_case_status"])
    except KeyError as e:
        raise QAPolicyError(f"정책에 {e} 가 없다 — {p}. **빠진 값을 추측하지 않는다**") from e
    return structural, FidelityCriterion(cases_verified=False, **fidelity_args), min_case_status
