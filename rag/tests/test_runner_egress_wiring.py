"""§11 반출 관문이 **실제로 생성을 막는가** (`rag/pipeline/runner.py` 배선).

🔴 **왜 판정 테스트와 따로 있나** — `test_guard_egress.py` 는 관문이 `BLOCK` 을
돌려주는지만 본다. 그런데 이 프로젝트가 이미 겪은 실패가 *"선언과 조립이 어긋나는 것"*
이다(`test_pipeline_order.py` 머리말: 계약 테스트 138건이 그걸 못 잡았다).
**관문이 BLOCK 을 내도 러너가 안 보면 근거는 그대로 나간다.** 그 자리를 여기서 잡는다.

무엇을 재는가 — `generator.generate` 가 **불렸나 안 불렸나**. 판정이 아니라 **집행**이다.

▲ 무거운 의존성을 안 쓴다 (D-036) — 가짜 검색기·가짜 생성기로 배선만 본다.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from rag.generators.base import AnswerResult
from rag.pipeline import PipelineSpec
from rag.pipeline.runner import QueryPipeline
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult
from rag.schema.chunk import Span
from rag.schema.snapshot import Governance, Sensitivity

ROOT = Path(__file__).resolve().parents[2]
CID = "c1"
SECRET = "고객사 근거 본문 — 이 문자열이 생성기에 닿으면 반출된 것이다"


class _Chunk:
    """청크 자리만 채운다. 러너가 읽는 필드만 있다."""
    def __init__(self) -> None:
        self.content = SECRET
        self.edition = None
        # 러너가 `c.lane.value` 를 읽는다 — 실제 청크의 lane 은 Enum 이다
        self.lane = type("L", (), {"value": "text"})()
        self.span = Span(unit="page", page_start=1, page_end=1)  # 실물 Chunk.span 과 같은 타입 (P-064 · 3b)


class _Retr(RetrieverBase):
    representation = "bm25"
    retriever_id = "fake"

    def search(self, query_vector, top_k, config):
        return RetrievalResult(
            query_id="q", experiment_id="t", query_text="q",
            hits=[RetrievalHit(rank=1, chunk_id=CID, score=1.0,
                               content_preview=SECRET[:160])],
            retriever_id=self.retriever_id, retriever_version="0",
            representation=self.representation, metric="bm25",
            stage_counts={})

    @classmethod
    def capability(cls):
        return {"available": True}


class _Gen:
    """🔴 **불렸는지를 기록한다.** 이 테스트의 계측기다."""
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate(self, query, contexts, case_id="c"):
        # ▲ `contexts` 는 이제 `ContextPackage` 다 (층 10 분리, 2026-09-21).
        # **여기서 조립하지 않는다** — 받은 것을 그대로 본다
        self.calls.append([c.content for c in contexts.items])
        return AnswerResult(case_id=case_id, query=query, answer="답",
                            context_ids=list(contexts.included_ids))


def _pipe(gov):
    # 🔴 **실제 `corpus/` 에 기대지 않는다** — gitignore 라 갓 받은 배포본엔 없다.
    # 생성 뒤 완성도 관문이 이 설정을 읽으므로 배포본에 들어가는 틀을 가리킨다
    spec = PipelineSpec(retriever="bm25", generate=True,
                        filter_config="corpus.example/query_filters.yaml")
    gen = _Gen()
    return QueryPipeline(spec, root=ROOT,
                         build_retriever=lambda _s: _Retr(),
                         embed_query=lambda q: [],
                         chunks_by_id={CID: _Chunk()},
                         search_config={"input_source": "content", "document_prefix": "", "query_prefix": "", "metric": "cosine"},
                         generator=gen, governance=gov), gen


def _gov(sens, allowed):
    return Governance(sensitivity=sens, external_llm_allowed=allowed,
                      statement="실험 목적이라 근거 본문의 외부 전송을 허용한다",
                      decided_by="고은", decided_at=date(2026, 9, 18))


def _span(tr, name):
    return next((s for s in tr.spans if s.name == name), None)


def test_no_governance_blocks_generation():
    """🔴 **선언을 안 넘기면 생성이 서야 한다.** 조용히 통과하면 이 관문은 없는 것이다.

    배선 기본값이 `governance=None` 이므로, 진입점이 넘기는 것을 **잊어도**
    근거가 나가지 않는다 — 실수의 방향이 안전한 쪽이어야 한다.
    """
    pipe, gen = _pipe(None)
    tr = pipe.run("질의")
    assert gen.calls == [], "🔴 근거가 생성기에 닿았다 — 관문이 집행되지 않았다"
    assert _span(tr, "egress").attrs["verdict"] == "block"
    g = _span(tr, "generate")
    assert g.skipped and g.attrs["skipped_by"] == "egress"
    assert tr.answer is None


def test_denied_blocks_generation():
    """코퍼스가 거부했으면 선언대로 막힌다."""
    pipe, gen = _pipe(_gov(Sensitivity.CONFIDENTIAL, False))
    tr = pipe.run("질의")
    assert gen.calls == []
    assert _span(tr, "egress").attrs["rules"] == ["external_llm_denied"]
    assert _span(tr, "generate").skipped


def test_allowed_lets_generation_through():
    """🔴 **막기만 하면 관문이 아니라 고장이다.** 허용된 코퍼스는 그대로 돌아야 한다."""
    pipe, gen = _pipe(_gov(Sensitivity.CONFIDENTIAL, True))
    tr = pipe.run("질의")
    assert len(gen.calls) == 1 and gen.calls[0] == [SECRET]
    assert _span(tr, "egress").attrs["verdict"] == "warn"
    assert tr.answer == "답"


def test_guard_runs_before_generation():
    """🔴 **순서가 계약이다.** 나간 뒤에 검사하면 아무 의미가 없다."""
    pipe, _ = _pipe(_gov(Sensitivity.PUBLIC, True))
    tr = pipe.run("질의")
    names = [s.name for s in tr.spans]
    assert names.index("egress") < names.index(pipe.spec.generator_model or "generate") \
        or names.index("egress") < len(names) - 1
    # 생성 span 은 모델 이름으로 찍힌다 — 이름을 박지 않고 **egress 뒤에 LLM span 이
    # 온다**는 것만 고정한다
    llm = [i for i, s in enumerate(tr.spans) if s.kind.value == "LLM"]
    assert llm and names.index("egress") < llm[0]


def test_blocked_run_records_why_not_just_that_it_stopped():
    """🔴 **막았다는 사실만으로는 다음 사람이 못 고친다.** 사유가 런 결과에 남아야 한다."""
    pipe, _ = _pipe(None)
    tr = pipe.run("질의")
    eg = _span(tr, "egress")
    assert eg.attrs["chunks"] == 1 and eg.attrs["chars"] > 0
    assert "거버넌스 선언이 없다" in _span(tr, "generate").attrs["reason"]


@pytest.mark.parametrize("gov,expect_called", [
    (None, False),
    (_gov(Sensitivity.CONFIDENTIAL, False), False),
    (_gov(Sensitivity.INTERNAL, False), False),
    (_gov(Sensitivity.CONFIDENTIAL, True), True),
    (_gov(Sensitivity.PUBLIC, True), True),
])
def test_execution_matrix(gov, expect_called):
    """판정표가 **집행으로 이어지는지**를 통째로 고정한다."""
    pipe, gen = _pipe(gov)
    pipe.run("질의")
    assert bool(gen.calls) is expect_called
