"""P06: invented fragments only; no model or network."""
from types import SimpleNamespace as NS

import pytest

from rag.context import ContextBuilder
from rag.generators.base import AnswerResult, ContextChunk
from rag.guards import check_citations, check_grounding
from rag.pipeline import PipelineSpec
from rag.pipeline.runner import QueryPipeline
from rag.query.base import FilterPlan, ResolvedFilter
from rag.schema.retrieval import RetrievalHit, RetrievalResult


def _chunk(text, axis):
    return NS(content=text, edition=None, lane=NS(value="text"),
              span=None, facets={"model": axis})


def _run(tmp_path, chunks, ids, answer, budget, reported_ids):
    calls = []

    class Retriever:
        retriever_id = "synthetic"

        def search(self, *args):
            return RetrievalResult(query_id="q", experiment_id="test", query_text="compare",
                hits=[RetrievalHit(rank=i, chunk_id=cid, score=1.0,
                                   content_preview="UNVERIFIED 998877")
                      for i, cid in enumerate(ids, 1)])

    class Generator:
        def generate(self, query, pkg, case_id):
            calls.append(pkg)
            return AnswerResult(case_id=case_id, query=query, answer=answer,
                                context_ids=reported_ids)

    plan = FilterPlan(query="compare", filters=[ResolvedFilter(
        axis="model", field="model", mode="hard", values=["A", "B", "C"],
        resolved_by=["synthetic"], rejected=[])])
    spec = PipelineSpec(retriever="bm25", generate=True, context_k=3,
                        max_context_chars=budget,
                        filter_config="unused.yaml")
    pipe = QueryPipeline(spec, root=tmp_path, build_retriever=lambda _: Retriever(),
                         embed_query=lambda _: pytest.fail("unexpected embedding"),
                         chunks_by_id=chunks, search_config={}, generator=Generator(),
                         governance=NS(sensitivity=NS(value="public"),
                                       external_llm_allowed=True))
    pipe._resolver = NS(resolve=lambda _: plan)
    trace = pipe.run("compare")
    return calls, {s.name: s.attrs for s in trace.spans}, trace


def test_pipeline_uses_same_delivered_evidence_for_three_guards(tmp_path):
    chunks = {"a": _chunk("value 123 " + "x" * 240, "A"),
              "b": _chunk("x" * 300 + " value 456", "B"),
              "c": _chunk("value 789", "C")}
    calls, spans, _ = _run(tmp_path, chunks, list(chunks),
                           "123 [1]. 456 [2]. 789 [3]", 500, [])
    assert len(calls) == 1
    pkg = calls[0]
    assert pkg.included_ids == ("a", "b")
    assert pkg.truncated_ids == ("b",) and pkg.dropped_ids == ("c",)
    assert "123" in pkg.context and "456" not in pkg.context and "789" not in pkg.context
    assert spans["grounding"]["ungrounded"] == 2
    assert "citation_out_of_range" in spans["grounding"]["rules"]
    assert spans["citation"]["out_of_range"] == 1
    assert spans["citation"]["supported_segments"] == 1
    assert spans["completeness"]["values"]["answered"] == ["A"]
    assert spans["completeness"]["values"]["missing"] == ["B", "C"]


def test_empty_delivered_context_never_falls_back_to_candidates(tmp_path):
    calls, spans, _ = _run(tmp_path, {"a": _chunk("value 456", "A")},
                           ["a"], "456 [1]", 200, ["a"])
    assert calls[0].context == "" and calls[0].delivered == ()
    assert spans["grounding"]["ungrounded"] == 1
    assert spans["citation"]["out_of_range"] == 1
    assert spans["completeness"]["in_context"] == 0


def test_missing_source_blocks_generation_even_with_allowed_governance(tmp_path):
    calls, spans, trace = _run(tmp_path, {}, ["unknown"], "unused", 500, [])
    assert calls == [] and trace.answer is None
    assert spans["egress"]["verdict"] == "block"
    assert spans["egress"]["rules"] == ["missing_authoritative_chunk"]
    assert spans["generate"]["skipped_by"] == "egress"


def test_noncontiguous_delivered_ranks_are_authoritative():
    pkg = ContextBuilder(context_k=2, max_context_chars=1000).assemble([
        ContextChunk(rank=2, chunk_id="a", content="123"),
        ContextChunk(rank=5, chunk_id="b", content="456")])
    pairs = pkg.delivered_pairs()
    ranks = [c.rank for c in pkg.delivered]
    assert ranks == [2, 5] and "[5]" in pkg.context
    assert not check_grounding("456 [5]", pairs, ranks=ranks).findings
    assert not check_citations("456 [5]", pairs, ranks=ranks).findings
    for check in (check_grounding, check_citations):
        assert "citation_out_of_range" in {
            f.rule for f in check("456 [1]", pairs, ranks=ranks).findings}


@pytest.mark.parametrize("ranks", [[], [1, 1], [0, 2], [1]])
def test_invalid_explicit_rank_maps_rejected(ranks):
    for check in (check_grounding, check_citations):
        with pytest.raises(ValueError, match="citation ranks"):
            check("123 [1]", [("a", "123"), ("b", "456")], ranks=ranks)


def test_prompt_preserves_literal_placeholders_in_transmitted_evidence(monkeypatch):
    import io
    import json

    from rag.generators.databricks_chat import DatabricksChatGenerator

    body = "value 123; literal {query} and {context}"
    pkg = ContextBuilder(context_k=1, max_context_chars=1000).assemble([
        ContextChunk(rank=1, chunk_id="a", content=body)])
    sent = []

    def fake_urlopen(req, **kwargs):
        sent.append(json.loads(req.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":"123 [1]"}}]}')

    from datetime import date
    from rag.schema.snapshot import Governance
    gov = Governance(sensitivity="public", external_llm_allowed=True, statement="synthetic test", decided_by="fixture", decided_at=date(2026, 1, 1))
    gen = DatabricksChatGenerator(governance=gov)
    monkeypatch.setattr(gen, "_auth", lambda: ("https://invalid.example", "dummy"))
    monkeypatch.setattr("rag.guards.transport._open", fake_urlopen)
    answer = gen.generate("question {context}", pkg)
    assert answer.error is None
    assert len(sent) == 1
    assert sent[0]["messages"][1]["content"] == (
        "근거:\n" + pkg.context + "\n\n질문: question {context}")
    assert pkg.delivered_pairs() == [("a", body)]


def test_prompt_without_context_placeholder_rejected():
    from rag.generators.prompts import PromptTemplate

    with pytest.raises(ValueError, match="context placeholder"):
        PromptTemplate(id="invalid", system="test", user="{query}").render_user("q", "source")
