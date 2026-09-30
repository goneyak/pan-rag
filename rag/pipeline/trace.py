"""실행 흔적 — **무엇이 어디를 거쳐 나왔나.**

어휘는 Arize Phoenix 의 `SpanKind` 를 빌렸다(코드가 아니라 **이름만**) —
`RETRIEVER` · `RERANKER` · `EMBEDDING` · `LLM` · `EVALUATOR` · `GUARDRAIL` · `CHAIN`.
표준과 통하는 이름을 쓰면 나중에 OTel 로 내보낼 때 매핑이 공짜다.
⚠️ Phoenix 자체는 **ELv2** 라 납품 제약이 있다. **설계를 보고 짓는 것은 그 제약을 안 받는다.**

🔴 **왜 필요한가 — 실측 2026-09-15.** `V32` 를 진단하려고 `fail_diag.py` 로 **재검색**했다.
그 런의 흔적이 남아 있었으면 그냥 열면 됐다. 그리고 재검색은 **같은 결과를 보장하지 않는다** —
그 사이 구성이 바뀌면 다른 것을 보고 진단하게 된다.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Any

from rag.schema.document import StrictModel
from rag.generators.base import AnswerResult
from rag.query.planner import ExecutionPlan
from rag.schema.retrieval import RetrievalHit


class SpanKind(str, Enum):
    CHAIN = "CHAIN"            # 전체 실행
    GUARDRAIL = "GUARDRAIL"    # 관문
    QUERY = "QUERY"            # 질의 이해·변환 (Phoenix 에 없는 것 — 우리 층 4-a)
    EMBEDDING = "EMBEDDING"
    RETRIEVER = "RETRIEVER"
    RERANKER = "RERANKER"
    POSTPROCESS = "POSTPROCESS"  # soft 필터 · 분해 · 중복제거 · MMR
    LLM = "LLM"
    EVALUATOR = "EVALUATOR"


class Span(StrictModel):
    """한 단계. **입력·출력·속성**을 다 담는다 — 하나라도 없으면 진단이 반쪽이 된다."""

    kind: SpanKind
    name: str
    ms: float = 0.0
    n_in: int | None = None
    n_out: int | None = None
    attrs: dict[str, Any] = {}
    note: str | None = None
    # 🔴 **건너뛴 단계도 남긴다.** "안 돌렸다" 와 "돌렸는데 아무 일 없었다" 는 다르다
    skipped: bool = False


class RunTrace(StrictModel):
    """실행 하나의 흔적. `spec` 이 **어떤 구성이었나**를 통째로 담는다.

    지금은 런 파일 이름(`runs.eval.cross_soft.jsonl`)에만 구성이 적혀 있어서
    파일이 15개로 불었고 `compare.py` 가 파일 두 개를 손으로 받는다.
    **구성을 결과 안에 넣으면** 그 문제가 사라진다.
    """

    run_id: str
    query: str
    spec: dict[str, Any] = {}
    spans: list[Span] = []
    result_ids: list[str] = []
    # 🔴 **id 만으로는 채점을 못 한다** — 점수·판본·lane 이 필요하다.
    # `eval_run` 이 이걸 `Hit` 으로 바꿔 채점기에 넘긴다. id 만 남기면 그 변환이 불가능해
    # 진입점이 파이프라인을 우회해 검색기를 직접 부르게 된다(=배선이 다시 갈라진다)
    hits: list[RetrievalHit] = []
    answer: str | None = None
    # 🔴 생성 결과 **원본**. `answer` 는 본문만이라 기권·오류·사용근거를 못 담는다.
    # `runs.answer.jsonl` 스키마가 이 객체라 채점(`ascore`)·판정(`judge`)이 이걸 읽는다
    answer_result: AnswerResult | None = None
    # P0-8 capability 판정 (P-067). None = gate 이전 판(옛 trace). UNSUPPORTED 면 hits·answer 가 비어 있는 게 정상이다
    plan: ExecutionPlan | None = None

    def add(self, kind: SpanKind, name: str, **kw: Any) -> Span:
        s = Span(kind=kind, name=name, **kw)
        self.spans.append(s)
        return s

    def timer(self, kind: SpanKind, name: str, **kw: Any) -> "_Timer":
        return _Timer(self, kind, name, kw)


class _Timer:
    """`with trace.timer(...) as s:` — 빠져나올 때 소요시간을 채운다."""

    def __init__(self, tr: RunTrace, kind: SpanKind, name: str, kw: dict) -> None:
        self.tr, self.kind, self.name, self.kw = tr, kind, name, kw

    def __enter__(self) -> Span:
        self.t0 = time.perf_counter()
        self.span = self.tr.add(self.kind, self.name, **self.kw)
        return self.span

    def __exit__(self, *exc: Any) -> None:
        self.span.ms = round((time.perf_counter() - self.t0) * 1000, 1)
