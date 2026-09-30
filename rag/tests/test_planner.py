"""P-067 · P0-8a — capability gate. **활성 규칙 0 이면 지금과 똑같이 돈다.**"""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.evaluation.planner_eval import PlannerCase, load_cases, score
from rag.pipeline.spec import PipelineSpec
from rag.query.planner import CapabilityPlanner, CapabilityRule, ExecutionPlan, PlanMode

ROOT = Path(__file__).resolve().parents[2]
AGG = CapabilityRule(id="R-AGG", pattern=r"건수를 모두", reason="requires_exhaustive_aggregation", status="active")


# ── planner ──────────────────────────────────────────────────────────────────
def test_no_rules_means_retrieve_and_says_so():
    p = CapabilityPlanner([]).plan("전체 문서에서 연도별 건수를 모두 세어줘")
    assert (p.mode, p.decided_by) == (PlanMode.RETRIEVE, "no_rules")


def test_draft_rule_is_recorded_not_applied():
    # 🔴 검증 전 규칙이 막으면 검증되지 않은 휴리스틱이 게이트가 된다
    r = CapabilityRule(id="R-D", pattern="모두", reason="x", status="draft")
    p = CapabilityPlanner([r]).plan("모두 세어줘")
    assert (p.mode, p.decided_by, p.draft_matches) == (PlanMode.RETRIEVE, "no_match", ["R-D"])


def test_active_rule_blocks_with_reason():
    p = CapabilityPlanner([AGG]).plan("연도별 건수를 모두 세어줘")
    assert (p.mode, p.unsupported_reason, p.decided_by) == (PlanMode.UNSUPPORTED, "requires_exhaustive_aggregation", "R-AGG")


def test_broken_regex_fails_at_load():
    with pytest.raises(ValidationError):
        CapabilityRule(id="R", pattern="(", reason="x")


def test_plan_reason_iff_unsupported():
    with pytest.raises(ValidationError):
        ExecutionPlan(mode=PlanMode.UNSUPPORTED, decided_by="r")
    with pytest.raises(ValidationError):
        ExecutionPlan(mode=PlanMode.RETRIEVE, decided_by="r", unsupported_reason="x")


def test_plan_does_not_own_retrieval_config():
    # 🔴 검색 구성은 ResolvedRecipe 가 정한다(P-063) — planner 가 들고 있으면 정본이 둘이 된다
    assert not {"retriever", "reranker", "top_k", "retrieval"} & set(ExecutionPlan.model_fields)


def test_load_missing_file_is_no_rules(tmp_path):
    assert CapabilityPlanner.load(tmp_path / "none.yaml").rules == []


def test_load_wrong_shape_fails(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text("rules: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="capability_rules"):
        CapabilityPlanner.load(f)


def test_plan_is_declared_before_rewrite_and_retrieval():
    order = PipelineSpec(retriever="bm25", rewrite=True).stage_order()
    assert order.index("query:plan") < order.index("query:rewrite") < order.index("retrieve:bm25")


# ── 파이프라인 — UNSUPPORTED 면 검색·생성을 안 한다 ──────────────────────────
def _pipe(planner):
    from rag.pipeline.runner import QueryPipeline
    called = {"build": 0}

    def build(_s):
        called["build"] += 1
        raise AssertionError("UNSUPPORTED 인데 검색기를 조립했다")

    pipe = QueryPipeline(PipelineSpec(retriever="bm25"), root=ROOT, build_retriever=build,
                         embed_query=lambda q: [], chunks_by_id={},
                         search_config={"input_source": "content", "document_prefix": "",
                                        "query_prefix": "", "metric": "cosine"},
                         planner=planner)
    return pipe, called


def test_unsupported_stops_before_search():
    pipe, called = _pipe(CapabilityPlanner([AGG]))
    tr = pipe.run("연도별 건수를 모두 세어줘")
    assert tr.plan.mode is PlanMode.UNSUPPORTED
    assert called["build"] == 0 and tr.hits == [] and tr.answer is None
    assert any(s.name == "plan" and "UNSUPPORTED" in (s.note or "") for s in tr.spans)


def test_default_pipeline_records_no_rules_plan():
    from rag.tests.test_runner_egress_wiring import _pipe as egress_pipe
    from rag.schema.snapshot import Governance, Sensitivity
    from datetime import date
    gov = Governance(sensitivity=Sensitivity.PUBLIC, external_llm_allowed=True, statement="t",
                     decided_by="t", decided_at=date(2026, 9, 28))
    pipe, _ = egress_pipe(gov)
    tr = pipe.run("아무 질문")
    assert (tr.plan.mode, tr.plan.decided_by) == (PlanMode.RETRIEVE, "no_rules")
    assert tr.hits, "규칙 0 이면 지금처럼 검색한다"


# ── 평가 세트 ───────────────────────────────────────────────────────────────
def _case(i, q, mode, status="approved"):
    return PlannerCase(id=i, query=q, expected_mode=mode, reason="r", status=status)


def test_score_penalizes_false_negatives_in_both_numbers():
    cases = [_case("1", "건수를 모두 세어줘", PlanMode.UNSUPPORTED),
             _case("2", "합계를 전부 내줘", PlanMode.UNSUPPORTED),      # 규칙에 안 걸린다 → FN
             _case("3", "A 값은", PlanMode.RETRIEVE),
             _case("4", "초안", PlanMode.RETRIEVE, status="draft")]
    r = score(cases, CapabilityPlanner([AGG]))
    assert r["confusion"] == {"TP": 1, "FN": 1, "FP": 0, "TN": 1}
    assert r["unsupported_recall"] == 0.5 and r["retrieve_precision"] == 0.5
    assert r["draft_skipped"] == 1 and r["errors"] == [{"id": "2", "kind": "FN", "expected": "UNSUPPORTED", "got": "RETRIEVE"}]


def test_score_without_positives_is_not_measured():
    r = score([_case("1", "A 값은", PlanMode.RETRIEVE)], CapabilityPlanner([]))
    assert r["unsupported_recall"] is None           # 안 쟀다 — 0 이 아니다


def test_example_set_loads_and_is_all_draft():
    cases = load_cases(ROOT / "corpus.example" / "planner-eval.jsonl")
    assert cases and all(c.status == "draft" for c in cases)
    assert {c.expected_mode for c in cases} == {PlanMode.UNSUPPORTED, PlanMode.RETRIEVE}


def test_unsupported_calls_nothing_downstream():
    """🔴 UNSUPPORTED 면 rewrite·임베딩·검색·생성 **호출 0** — 자리(injection 뒤 · rewrite 앞)를 한 번에 고정한다."""
    from rag.pipeline.runner import QueryPipeline
    calls = {"rewrite": 0, "embed": 0, "build": 0, "generate": 0}

    class _Gen:
        def generate(self, *a, **k):
            calls["generate"] += 1

    def embed(q):
        calls["embed"] += 1
        return []

    def build(_s):
        calls["build"] += 1

    pipe = QueryPipeline(PipelineSpec(retriever="dense", rewrite=True, generate=True), root=ROOT,
                         build_retriever=build, embed_query=embed, chunks_by_id={},
                         search_config={"input_source": "content", "document_prefix": "",
                                        "query_prefix": "", "metric": "cosine"},
                         generator=_Gen(), planner=CapabilityPlanner([AGG]))
    orig = pipe._rewrite
    def counting_rewrite(q, tr):
        calls["rewrite"] += 1
        return orig(q, tr)
    pipe._rewrite = counting_rewrite
    tr = pipe.run("연도별 건수를 모두 세어줘")
    assert tr.plan.mode is PlanMode.UNSUPPORTED
    assert calls == {"rewrite": 0, "embed": 0, "build": 0, "generate": 0}
