"""Synthetic P04 regressions; no external calls."""
from __future__ import annotations

import pytest

from rag.evaluation.retrieval import EVALUATOR_VERSION, FailureStage, Hit, match_evidence, score_case
from rag.schema.case import CaseSplit, CaseStatus, GoldAnchor, GoldEvidence, GoldenCase, MatchMode, SourceLocator


def evidence(values=None, mode=MatchMode.ANCHOR, edition="v1"):
    return GoldEvidence(evidence_id="e1", source_document_id="manual-a", edition=edition,
                        locator=SourceLocator(page_start=1, page_end=1), modality="table",
                        anchors=[GoldAnchor(label="Model A", values=values if values is not None else ["50", "12"])],
                        evidence_text="reference phrase", match_policy=mode)


TABLE = "Model | Price | Warranty\nModel A | 50 | 12 months\nModel B | 80 | 24 months"


@pytest.mark.parametrize("values", [["80", "24"], ["50", "24"], ["80", "12"]])
def test_cross_row_values_are_not_creditable(values):
    assert match_evidence(evidence(values=values), TABLE) is None


@pytest.mark.parametrize("sep", ["\n", "\r\n"])
def test_same_serialized_row_matches(sep):
    assert match_evidence(evidence(), TABLE.replace("\n", sep)) == "anchor"


@pytest.mark.parametrize("text", ["Model A | -15", "Model A | −15", "Model A | 15.2", "Model A | 115"])
def test_numeric_sign_and_boundary(text):
    assert match_evidence(evidence(values=["15"]), text) is None


def test_explicit_negative_is_matched():
    assert match_evidence(evidence(values=["-15"]), "Model A | -15") == "anchor"


@pytest.mark.parametrize("mode,expected", [
    (MatchMode.SPAN, "span"), (MatchMode.ANCHOR, None),
    (MatchMode.SPAN_AND_ANCHOR, None), (MatchMode.SPAN_OR_ANCHOR, "span"),
])
def test_match_policy_is_preserved(mode, expected):
    assert match_evidence(evidence(values=["80"], mode=mode), TABLE + "\nreference phrase") == expected


def case(ev=None):
    return GoldenCase(case_id="test", query="price and warranty", type="table", answerable=True,
                      split=CaseSplit.DEV, status=CaseStatus.DRAFT, gold_evidence=[ev or evidence()])


@pytest.mark.parametrize("doc,edition,expected", [
    ("manual-a", "v1", True), ("manual-b", "v1", False),
    ("manual-a", "v2", False), (None, "v1", False),
    ("manual-a", None, False), (None, None, False),
])
def test_document_and_edition_identity(doc, edition, expected):
    h = Hit(rank=1, chunk_id="c1", content=TABLE, document_id=doc, edition=edition)
    res = score_case(case(), [h])
    assert (res.status == "pass") is expected
    assert res.recall_at["1"] == float(expected)
    assert res.evaluator_version == EVALUATOR_VERSION


def test_edition_is_optional_only_when_gold_does_not_declare_it():
    h = Hit(rank=1, chunk_id="c1", content=TABLE, document_id="manual-a")
    assert score_case(case(evidence(edition=None)), [h]).status == "pass"


def test_wrong_document_diagnostic():
    h = Hit(rank=1, chunk_id="c1", content=TABLE, document_id="manual-b", edition="v1")
    assert score_case(case(), [h]).failure_stage == FailureStage.WRONG_DOCUMENT


def test_paired_synthetic_rank_example():
    wrong = Hit(rank=1, chunk_id="wrong", content="Model A | 80 | 24\nModel B | 50 | 12",
                document_id="manual-a", edition="v1")
    right = Hit(rank=2, chunk_id="right", content=TABLE, document_id="manual-a", edition="v1")
    res = score_case(case(), [wrong, right])
    assert res.first_relevant_rank == 2
    assert res.recall_at["1"] == 0
    assert res.recall_at["3"] == 1
    assert [m.chunk_id for m in res.matched] == ["right"]
