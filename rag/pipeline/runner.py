"""`QueryPipeline` — 스펙을 받아 **순서대로** 돌고 **흔적을 남긴다.**

이 객체가 `eval_run`·`answer_run`·`fail_diag` 의 배선을 대체한다.
세 곳에 복사돼 있던 `if` 나열이 사라지고, **순서는 `PipelineSpec.stage_order()` 만** 안다.

🔴 **무거운 의존성은 전부 지연 import** 다 (D-036). 이 모듈을 불러오는 것만으로
torch·numpy·yaml 이 필요해지면 계약 테스트가 죽는다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from rag.pipeline.spec import PipelineSpec
from rag.pipeline.trace import RunTrace, SpanKind


def axis_value(chunk, field: str):
    """청크에서 축 값을 꺼낸다. **`facets` 가 정본이고 1급 필드는 별명이다** (P-011).

    🔴 `getattr` 만 쓰면 `facets` 에만 있는 축(새 코퍼스의 `model` 등)을 못 찾고
    **`None` 이 되어 완성도 관문이 전부 "검색 탓" 으로 귀속한다** — 거짓 귀속이다.
    """
    v = (chunk.facets or {}).get(field)
    return v if v is not None else getattr(chunk, field, None)


def completeness_inputs(plan, chunk_ids: list[str], chunks: dict, *, fragments=None):
    """완성도 관문에 넘길 `(축 이름, 요구 값, 컨텍스트)`.

    🔴 **축 이름을 박지 않는다** `[2026-09-17]`. 전에는 `f.axis == "edition"` 과
    `chunk.edition` 을 직접 읽어서, 축이 `edition` 이 아닌 코퍼스에서는 `required` 가
    **항상 비고 관문이 조용히 건너뛰었다** — 그리고 그 사실이 *"질의가 단일 항목"* 으로
    기록됐다(P-019 가 사유를 갈라 이게 드러났다).
    ⇒ 축 이름도 **어느 필드를 볼지도 설정이 이미 선언한다**
    (`ResolvedFilter.axis` · `.field`). 여기서 다시 정하지 않는다.

    🔴 **축이 둘 이상이면 판정하지 않는다.** 관문이 `not_checked` 에
    *"축이 하나일 때만 본다"* 고 선언해 뒀다 — 하나를 골라 재면 그 수가 거짓이다.
    """
    if len(plan.filters) != 1:
        return (plan.filters[0].axis if plan.filters else "unknown"), [], []
    f = plan.filters[0]
    pairs = ([(cid, chunks[cid].content) for cid in chunk_ids if cid in chunks]
             if fragments is None else fragments)
    ctx = [(cid, text, axis_value(chunks[cid], f.field))
           for cid, text in pairs if cid in chunks]
    return f.axis, f.values, ctx


class QueryPipeline:
    """질의 → (근거, 답, 흔적).

    부품은 **주입받는다** — 파이프라인은 검색기·리랭커·생성기를 만들지 않는다.
    만들기 시작하면 이 파일이 모든 어댑터를 알게 되고, 그때부터 못 바꾼다.
    """

    def __init__(self, spec: PipelineSpec, *, root: Path,
                 build_retriever: Callable[[PipelineSpec], Any],
                 embed_query: Callable[[str], list[float]],
                 chunks_by_id: dict,
                 search_config: dict,
                 generator: Any | None = None,
                 governance: Any | None = None,
                 embed_query_sparse: Callable[[str], dict | None] | None = None,
                 planner: Any | None = None) -> None:
        """`embed_query_sparse` 는 **learned sparse 검색기를 쓸 때만** 필요하다.

        🔴 **`embed_query` 의 반환 타입을 넓히지 않은 이유** — 이 콜백은 진입점 네 곳이
        넘긴다. 타입을 바꾸면 sparse 를 안 쓰는 경로까지 전부 고쳐야 하고, 그중 하나를
        빠뜨리면 **런타임에야 터진다.** 기본값 `None` 이라 기존 호출은 그대로 돈다.
        """
        spec.assert_order_valid()          # 🔴 실행 전에 순서를 검사한다
        if spec.generate and generator is None:
            raise ValueError("generate=True requires a wired generator")
        if spec.needs_sparse_query() and embed_query_sparse is None:
            raise ValueError("learned sparse requires embed_query_sparse callback")
        # 🔴 **검색 설정은 받는다** (P0-2 2e) — 전엔 아래 `search()` 호출에 prefix·metric 이
        # 리터럴로 박혀 있었다(CONFIG 세 벌 중 하나). `ResolvedRecipe.search_config()` 를 넘긴다.
        # 기본값이 없다: 빠뜨리면 여기서 TypeError 로 선다
        self.search_config = dict(search_config)
        self.spec = spec
        self.root = root
        self.build_retriever = build_retriever
        self.embed_query = embed_query
        self.embed_query_sparse = embed_query_sparse
        self.chunks = chunks_by_id
        self.generator = generator
        # 🔴 **기본이 None 이고, None 이면 반출 관문이 막는다.** 안 넘기면 조용히
        # 통과하는 게 아니라 생성이 서는 쪽이 맞다 — 반출은 되돌릴 수 없다
        self.governance = governance
        self._retr = None
        self._rewriter = None
        self._resolver = None
        # 🔴 **capability gate** (P-067 · P0-8a). 안 넘기면 **규칙 0 planner** — 전부 RETRIEVE, 지금 동작과 같다.
        # 규칙을 코퍼스 선언에서 읽어 넘기는 배선은 8b(평가 세트로 검증된 규칙이 생긴 뒤)
        if planner is None:
            from rag.query.planner import CapabilityPlanner
            planner = CapabilityPlanner([])
        self.planner = planner

    # ── 부품 준비 (지연) ────────────────────────────────────────────────
    def _retriever(self):
        if self._retr is None:
            self._retr = self.build_retriever(self.spec)
        return self._retr

    def _rewrite(self, q: str, tr: RunTrace) -> str:
        if not self.spec.rewrite:
            tr.add(SpanKind.QUERY, "rewrite", skipped=True)
            return q
        if self._rewriter is None:
            from rag.query import QueryRewriter
            self._rewriter = QueryRewriter.load(self.root / self.spec.filter_config,
                                                  expected_digest=self.spec._filter_config_digest)
        with tr.timer(SpanKind.QUERY, "rewrite") as s:
            rw = self._rewriter.rewrite(q)
            s.attrs = {"steps": [st.rule for st in rw.steps], "changed": rw.changed}
            return rw.rewritten

    # ── 실행 ────────────────────────────────────────────────────────────
    def run(self, query: str, run_id: str = "run") -> RunTrace:
        tr = RunTrace(run_id=run_id, query=query, spec=self.spec.as_dict())
        sp = self.spec

        # A2 요청 검증
        if sp.validate_request:
            from rag.guards import check_request
            with tr.timer(SpanKind.GUARDRAIL, "request") as s:
                g = check_request(query)
                s.attrs = {"verdict": g.verdict.value, "rules": [f.rule for f in g.findings]}
                if g.blocked:
                    # 🔴 막았으면 **거기서 끝낸다.** 뒤 단계를 돌리면 비용만 든다
                    s.note = "차단 — 뒤 단계를 돌리지 않는다"
                    return tr
        else:
            tr.add(SpanKind.GUARDRAIL, "request", skipped=True)

        # A4 질의 인젝션
        if sp.check_injection:
            from rag.guards import check_injection
            with tr.timer(SpanKind.GUARDRAIL, "injection_query") as s:
                g = check_injection(query, [])
                s.attrs = {"verdict": g.verdict.value, "rules": [f.rule for f in g.findings]}

        # P0-8 capability gate — **검색 구성을 고르지 않는다.** 지금 kit 로 실행해도 되는가만 본다(P-067).
        # rewrite·임베딩 **앞**이다 — 막을 질의에 비용을 쓰지 않는다. 규칙은 **원문**에 건다
        with tr.timer(SpanKind.QUERY, "plan") as s:
            plan = self.planner.plan(query)
            s.attrs = plan.model_dump(mode="json")
        tr.plan = plan
        if plan.mode.value == "UNSUPPORTED":
            # 🔴 top-k 일부로 **전체 집합에 대한 답**을 말하지 않는다 — 검색·생성 없이 이유를 남기고 끝낸다
            s.note = f"UNSUPPORTED — {plan.unsupported_reason} ({plan.decided_by}) · 검색·생성 안 함"
            return tr

        q_text = self._rewrite(query, tr)

        # 임베딩 — **무엇이 필요한지는 스펙이 답한다** (검색기가 늘어도 이 조건문은 안 고친다)
        if not sp.needs_dense_query():
            tr.add(SpanKind.EMBEDDING, "query", skipped=True,
                   note=f"{sp.retriever} — dense 벡터 불필요")
            qvec: list[float] = []
        else:
            with tr.timer(SpanKind.EMBEDDING, "query") as s:
                qvec = self.embed_query(q_text)
                s.attrs = {"dim": len(qvec)}

        # 질의 sparse — learned sparse 검색기만 쓴다
        q_sparse: dict | None = None
        if sp.needs_sparse_query():
            if self.embed_query_sparse is None:
                # 🔴 조용히 None 을 넘기지 않는다 — 검색기가 빈 순위를 내면
                # `hybrid_sparse` 가 **dense 단독**이 되고 그게 "sparse 가 안 듣는다" 로 읽힌다
                raise ValueError(
                    f"retriever={sp.retriever} 인데 embed_query_sparse 가 주입되지 않았다 — "
                    f"배선(진입점)을 확인한다")
            with tr.timer(SpanKind.EMBEDDING, "query_sparse") as s:
                q_sparse = self.embed_query_sparse(q_text)
                if q_sparse is None:
                    raise ValueError("configured sparse encoder returned no sparse representation")
                s.attrs = {"tokens": len(q_sparse)}

        # 검색 + 리랭킹 + 후처리 — 조립된 검색기가 한 번에 돈다.
        # 🔴 각 층의 내부 기록(`resolved_filters`·`score_breakdown`·`stage_counts`)을
        # span 속성으로 끌어올린다. 그게 이 층의 존재 이유다
        # 🔴 **후처리(soft필터·dedup·분해·MMR)는 전부 검색기 체인 안에 있다.**
        # 여기서 따로 돌리지 않는다 — `[리뷰 지적 2026-09-15]` 전에는 dedup 만 이 자리에
        # 있어서 **선언(`stage_order()`)과 실행 순서가 어긋났다.** 지금은 `wiring` 이
        # 순서대로 감싸고 `assert_wiring_matches_spec()` 이 조립 직후 대조한다
        retr = self._retriever()
        with tr.timer(SpanKind.RETRIEVER, retr.retriever_id, n_in=len(self.chunks)) as s:
            res = retr.search(qvec, sp.top_k,
                              {**self.search_config, "query_text": q_text,
                               # BM25 가 `query_text` 를 받는 것과 같은 규약 —
                               # 부품이 필요한 질의 표현을 config 에서 꺼낸다
                               "query_sparse": q_sparse})
            s.n_out = len(res.hits)
            s.attrs = {"metric": res.metric, "stage_counts": res.stage_counts,
                       "resolved_filters": res.resolved_filters,
                       "chain": res.retriever_id}

        hits = list(res.hits)[:sp.top_k]
        for i, h in enumerate(hits, start=1):
            h.rank = i
        tr.result_ids = [h.chunk_id for h in hits]
        tr.hits = hits                      # 채점·진단이 점수와 판본을 봐야 한다

        if not sp.generate:
            tr.add(SpanKind.LLM, "generate", skipped=True)
            return tr

        # 🔴 **층 10 이 후보를 고른다** `[09-21]` — 전엔 `hits[:sp.context_k]` 가
        # 이 함수에 **두 번**(관문용·생성용) 있었다. 선택 규칙이 두 벌이면 곧 갈라진다
        from rag.context import ContextBuilder
        from rag.context.builder import MissingContextError
        try:
            pkg = ContextBuilder(context_k=sp.context_k,
                                 max_context_chars=sp.max_context_chars).build(hits, self.chunks)
        except MissingContextError:
            tr.add(SpanKind.GUARDRAIL, "injection_context", skipped=True)
            tr.add(SpanKind.GUARDRAIL, "egress",
                   attrs={"verdict": "block", "rules": ["missing_authoritative_chunk"]})
            tr.add(SpanKind.LLM, "generate", skipped=True,
                   attrs={"skipped_by": "egress", "reason": "missing_authoritative_chunk"})
            return tr
        # E6 근거 인젝션 → 생성 → F4 근거 일치
        # ▲ 관문은 **선택된 후보 전체**를 본다 — 예산에 밀려 빠진 것도 이미 우리 손을 떠날
        # 후보였다. 미확인 청크는 위에서 차단한다. 사후 검증은 실제 전달 본문만 본다.
        ctx = pkg.as_pairs()
        delivered = pkg.delivered_pairs()
        ranks = [c.rank for c in pkg.delivered]
        from rag.guards import check_grounding, check_injection
        with tr.timer(SpanKind.GUARDRAIL, "injection_context", n_in=len(ctx)) as s:
            g = check_injection("", ctx)
            s.attrs = {"verdict": g.verdict.value, "rules": [f.rule for f in g.findings]}

        # 🔴 §11 반출 관문 — **생성 호출 앞**이다. 나간 뒤에 보면 늦는다.
        # `check_injection` 은 들어오는 것을 보고, 이건 **나가는 것**을 본다
        from rag.guards import check_egress
        with tr.timer(SpanKind.GUARDRAIL, "egress", n_in=len(ctx)) as s_eg:
            eg = check_egress(query, ctx, governance=self.governance)
            s_eg.attrs = {"verdict": eg.verdict.value,
                          "rules": [f.rule for f in eg.findings], **eg.stats}
        if eg.blocked:
            # 막혔으면 **생성을 건너뛴다.** 아래 관문들(grounding·citation·완성도)은
            # 답이 있어야 도는 것이라 같이 건너뛴다 — `sp.generate=False` 와 같은 경로다
            tr.add(SpanKind.LLM, "generate", skipped=True,
                   attrs={"skipped_by": "egress",
                          "reason": eg.findings[0].detail if eg.findings else "blocked"})
            return tr

        cc = pkg.delivered      # 실제 전달 조각
        with tr.timer(SpanKind.LLM, self.spec.generator_model, n_in=len(cc)) as s:
            ar = self.generator.generate(query, pkg, case_id=run_id)
            tr.answer = ar.answer
            tr.answer_result = ar          # 채점·판정이 읽는 정본 (runs.answer.jsonl 스키마)
            s.attrs = {"abstained": ar.abstained, "error": ar.error,
                       "context_chars": ar.context_chars, **ar.raw_meta,
                       # 토큰 **추정치**(글자/1.79) — 예산은 여전히 글자 수다. 진단용으로 span 에만 남긴다
                       "estimated_tokens": pkg.estimated_tokens}

        with tr.timer(SpanKind.GUARDRAIL, "grounding") as s:
            g = check_grounding(tr.answer or "", delivered, query=query, ranks=ranks)
            s.attrs = {"verdict": g.verdict.value, "rules": [f.rule for f in g.findings],
                       **g.stats}

        # F3-b 인용 검증 — `grounding` 의 인용 검사는 집합 교집합이라 느슨하다.
        # 🔴 **`ranks` 를 넘긴다.** 생성기는 `[{rank}]` 로 번호를 찍는데 컨텍스트 상한에
        # 걸려 근거가 버려지면(`dropped`) 번호가 건너뛴다 — 인덱스로 대조하면 **엉뚱한
        # 근거와 맞춰본다.** 여기서만 rank 를 알 수 있으므로 여기서 넘겨야 한다
        from rag.guards import check_citations
        with tr.timer(SpanKind.GUARDRAIL, "citation", n_in=len(delivered)) as s:
            gc = check_citations(tr.answer or "", delivered, ranks=ranks, query=query)
            s.attrs = {"verdict": gc.verdict.value, "rules": [f.rule for f in gc.findings],
                       **gc.stats}

        # F5 물은 만큼 답했나 — **못 답한 것이 검색 탓인지 생성 탓인지 가른다** (D-046).
        # 🔴 요구 축 값은 **검색 때와 같은 resolver** 로 뽑는다. 다른 규칙을 쓰면
        # "검색은 4판본을 찾았는데 완전성은 3판본을 기대" 같은 어긋남이 조용히 생긴다
        from rag.guards import check_completeness
        from rag.query import FilterResolver
        if self._resolver is None:
            self._resolver = FilterResolver.load(self.root / self.spec.filter_config,
                                                  expected_digest=self.spec._filter_config_digest)
        # 🔴 **축 이름을 박지 않는다** `[2026-09-17]`. 전에는 `f.axis == "edition"` 과
        # `chunk.edition` 을 직접 읽어서, 축이 `edition` 이 아닌 코퍼스에서는 `required` 가
        # **항상 비고 관문이 조용히 건너뛰었다** — 그리고 그 사실이 *"질의가 단일 항목"* 으로
        # 기록됐다(P-019 가 사유를 갈라 이게 드러났다).
        # ⇒ 축 이름도 **어느 필드를 볼지도 설정이 이미 선언한다** (`ResolvedFilter.axis`·`.field`).
        plan = self._resolver.resolve(query)
        axis_name, required, c3 = completeness_inputs(
            plan, list(pkg.included_ids), self.chunks, fragments=delivered)
        with tr.timer(SpanKind.GUARDRAIL, "completeness", n_in=len(required)) as s:
            gm = check_completeness(tr.answer or "", c3, required,
                                    axis=axis_name, query=query)
            s.attrs = {"verdict": gm.verdict.value, "rules": [f.rule for f in gm.findings],
                       "axes_in_plan": len(plan.filters), **gm.stats}
        return tr


