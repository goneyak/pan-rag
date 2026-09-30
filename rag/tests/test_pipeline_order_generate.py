"""선언(`stage_order()`) ↔ **런타임 trace** 순서가 같은지 고정한다 — **생성 가지**.

🔴 **왜 따로 필요한가 — `[09-21 실측]`.**
`test_pipeline_order.py` 는 선언↔조립을 묶지만 그 조립은 **검색 체인**(`retrieve:`·`post:`)
뿐이다. 생성 가지의 단계들(`guard:*`·`generate`)은 체인이 아니라 `QueryPipeline.run()`
**본문**에 있어서, 선언과 묶인 적이 **한 번도 없었다.**

그 틈으로 실제 결함이 하나 살아 있었다 — **§11 반출 관문이 실행에는 있는데 선언에는 없었다.**
관문은 `runner.py` 에서 `injection_context` 와 `generate` 사이에 무조건 서고 `BLOCK` 이면
생성을 건너뛰는데, `stage_order()` 에는 그 단계가 없었다. **선언만 읽는 검사는 그 관문을 못 본다.**

**무엇을 재는가** — 가짜 부품으로 파이프라인을 한 번 돌리고, **trace 에 찍힌 span 순서**를
`stage_order()` 의 생성 가지와 **글자 단위로 대조**한다. 어느 한쪽만 고치면 터진다.

▲ 무거운 의존성을 안 쓴다 (D-036) — 가짜 검색기·가짜 생성기.
▲ 실제 `corpus/` 에 기대지 않는다 — gitignore 라 갓 받은 배포본엔 없다.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from rag.generators.base import AnswerResult
from rag.pipeline import PipelineSpec
from rag.pipeline.runner import QueryPipeline
from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult
from rag.schema.chunk import Span
from rag.schema.snapshot import Governance, Sensitivity
from rag.pipeline.trace import SpanKind

ROOT = Path(__file__).resolve().parents[2]
CID = "c1"

#: 생성 가지의 시작. 여기부터 대조한다 — 앞쪽(질의 가드·검색)은 기존 테스트가 본다
BRANCH_HEAD = "guard:injection_context"


class _Chunk:
    def __init__(self) -> None:
        self.content = "근거 본문"
        self.edition = None
        self.lane = type("L", (), {"value": "text"})()
        self.span = Span(unit="page", page_start=1, page_end=1)  # 실물 Chunk.span 과 같은 타입 (P-064 · 3b)


class _Retr(RetrieverBase):
    representation = "bm25"
    retriever_id = "fake"

    def search(self, query_vector, top_k, config):
        return RetrievalResult(
            query_id="q", experiment_id="t", query_text="q",
            hits=[RetrievalHit(rank=1, chunk_id=CID, score=1.0,
                               content_preview="근거 본문")],
            retriever_id=self.retriever_id, retriever_version="0",
            representation=self.representation, metric="bm25",
            stage_counts={})

    @classmethod
    def capability(cls):
        return {"available": True}


class _Gen:
    def generate(self, query, contexts, case_id="c"):
        return AnswerResult(case_id=case_id, query=query, answer="답 [1]",
                            context_ids=list(contexts.included_ids))


def _spec() -> PipelineSpec:
    return PipelineSpec(retriever="bm25", generate=True,
                        filter_config="corpus.example/query_filters.yaml")


def _run(gov):
    spec = _spec()
    pipe = QueryPipeline(spec, root=ROOT,
                         build_retriever=lambda _s: _Retr(),
                         embed_query=lambda q: [],
                         chunks_by_id={CID: _Chunk()},
                         search_config={"input_source": "content", "document_prefix": "", "query_prefix": "", "metric": "cosine"},
                         generator=_Gen(), governance=gov)
    return spec, pipe.run("질의")


def _gov(allowed: bool):
    return Governance(sensitivity=Sensitivity.CONFIDENTIAL, external_llm_allowed=allowed,
                      statement="실험 목적이라 근거 본문의 외부 전송을 허용한다",
                      decided_by="고은", decided_at=date(2026, 9, 18))


def _declared_branch(spec: PipelineSpec) -> list[str]:
    order = spec.stage_order()
    return order[order.index(BRANCH_HEAD):]


def _runtime_branch(tr) -> list[str]:
    """trace 의 span 을 선언 어휘로 번역한다.

    🔴 **`generate` 는 span 이름이 모델명이다** (`tr.timer(LLM, self.spec.generator_model)`).
    그래서 이름이 아니라 **`SpanKind.LLM` 여부**로 옮긴다 — 모델을 바꿔도 안 깨진다.
    """
    out = []
    for s in tr.spans:
        if s.kind == SpanKind.GUARDRAIL:
            out.append(f"guard:{s.name}")
        elif s.kind == SpanKind.LLM:
            out.append("generate")
    return out[out.index(BRANCH_HEAD):] if BRANCH_HEAD in out else out


def test_declared_generate_branch_matches_runtime():
    """🔴 **선언과 실행이 같아야 한다.** 이 프로젝트에서 어긋남은 그 자체로 결함이다."""
    spec, tr = _run(_gov(True))
    assert _runtime_branch(tr) == _declared_branch(spec), (
        "선언과 실행이 어긋났다\n"
        f"  선언: {_declared_branch(spec)}\n"
        f"  실행: {_runtime_branch(tr)}")


def test_egress_is_declared_between_injection_and_generate():
    """**자리까지 고정한다.** 나가기 전에 서야 의미가 있다 — 뒤에 두면 이미 나간 뒤다."""
    order = _spec().stage_order()
    assert order.index("guard:injection_context") < order.index("guard:egress") \
        < order.index("generate")


def test_egress_cannot_be_turned_off():
    """▲ **끌 수 있으면 관문이 아니다.** 어떤 구성에서도 생성이 켜지면 함께 선다."""
    for kw in ({}, {"validate_request": False, "check_injection": False},
               {"reranker": "bge_reranker_v2_m3"}, {"filter_mode": "hard"}):
        order = PipelineSpec(retriever="bm25", generate=True, **kw).stage_order()
        assert "guard:egress" in order, f"구성 {kw} 에서 관문이 사라졌다"


def test_blocked_run_still_matches_declaration():
    """🔴 **막힌 런도 어긋나면 안 된다.**

    관문이 막으면 `generate` 가 `skipped` 로 찍히고 뒤 관문들은 아예 안 돈다.
    그건 선언과 **다른 것이 아니라 잘린 것**이다 — 선언의 **접두사**여야 한다.
    """
    spec, tr = _run(_gov(False))
    runtime, declared = _runtime_branch(tr), _declared_branch(spec)
    assert runtime == declared[:len(runtime)], (
        f"막힌 런이 선언의 접두사가 아니다\n  선언: {declared}\n  실행: {runtime}")
    assert runtime[-1] == "generate"        # 건너뛴 채로라도 찍힌다 — 조용히 사라지지 않는다
    assert tr.answer is None
