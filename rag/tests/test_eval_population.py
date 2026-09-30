"""평가 지표의 **모집단**을 잰다 — 값이 맞나가 아니라 *"무엇으로 나눴나"* 다.

이 모듈(`evaluation/retrieval.py`)은 첫 줄부터 이렇게 적어뒀다:

    🔴 `not_in_index` 를 `retrieval_miss` 와 반드시 가른다. 둘을 뭉개면
       **파서·청킹 결함을 검색 탓으로 읽는다** — 이 프로젝트에서 가장 비싼 오진이다.

그런데 요약 지표의 분모가 전체 케이스였다. **규칙을 적어둔 파일이 그 규칙을 어겼다.**
"""

from __future__ import annotations

from rag.evaluation.retrieval import CaseResult, FailureStage, RunResult


def case(cid: str, *, stage: FailureStage | None, recall: float,
         rank: int | None = None) -> CaseResult:
    return CaseResult(
        case_id=cid, type="doc-hit", status="pass" if recall >= 1.0 else "fail",
        failure_stage=stage, first_relevant_rank=rank,
        recall_at={"1": recall, "3": recall, "5": recall, "10": recall},
        hit_at={"1": bool(rank == 1), "3": False, "5": False, "10": False})


def test_summary_states_its_population():
    """🔴 **모집단을 말하지 않는 비율은 거짓이다.** 분모에 무엇이 들어갔는지 나와야 한다."""
    r = RunResult(top_k=10, cases=[
        case("c1", stage=None, recall=1.0, rank=1),
        case("c2", stage=FailureStage.NOT_IN_INDEX, recall=0.0),
    ])
    pop = r.summary()["population"]
    assert pop == {**pop, "cases": 2, "not_in_index": 1, "scorable": 1}


def test_not_in_index_cases_do_not_drag_the_scorable_metric():
    """색인에 없는 gold 는 **파싱·청킹 결함**이다. 검색기가 통과할 방법이 없다.
    그걸 분모에 넣은 수는 *"검색이 못 찾았다"* 고 말하는 것이다."""
    r = RunResult(top_k=10, cases=[
        case("c1", stage=None, recall=1.0, rank=1),
        case("c2", stage=FailureStage.NOT_IN_INDEX, recall=0.0),
    ])
    s = r.summary()
    assert s["recall@10"] == 0.5             # 전체 모집단 — 기존 정의 그대로다
    assert s["scorable"]["recall@10"] == 1.0  # 🔴 재현 가능한 모집단에서는 만점이다


def test_legacy_metric_definitions_are_not_swapped():
    """🔴 **기존 키의 정의를 바꾸지 않는다** — 과거 런과 어느 정의로 비교하는지
    알 수 없게 된다. 새 모집단은 **병기**한다 (D-030 되돌릴 조건)."""
    r = RunResult(top_k=10, cases=[
        case("c1", stage=None, recall=1.0, rank=2),
        case("c2", stage=FailureStage.NOT_IN_INDEX, recall=0.0),
    ])
    s = r.summary()
    assert s["cases"] == 2
    assert s["mrr"] == round(0.5 / 2, 4)                 # 분모 = 전체
    assert s["scorable"]["mrr"] == round(0.5 / 1, 4)     # 분모 = 재현 가능분


def test_empty_scorable_population_makes_no_number():
    """🔴 분모가 0일 때 `0.0` 을 내면 *"전부 실패"* 와 *"잴 케이스가 없다"* 가 같아진다."""
    r = RunResult(top_k=10, cases=[case("c1", stage=FailureStage.NOT_IN_INDEX, recall=0.0)])
    sc = r.summary()["scorable"]
    assert sc["cases"] == 0
    assert "recall@10" not in sc and "mrr" not in sc
