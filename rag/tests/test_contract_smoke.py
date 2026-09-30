"""계약 연기 테스트 — **실물 문자열로** 7층을 한 바퀴 통과시킨다.

값은 상상하지 않았다. 전부 `knowledge/` 의 실측에서 가져왔다:
  · G-01 — 같은 문장의 pypdf / DeepDOC 대조 (2026년 2월 판 7쪽)
  · G-02 — DeepDOC 표 HTML
  · C-02 — PDF 북마크 계층
  · G-07 — 키워드 점수 0.243

두 가지를 잰다:
  (1) 정상 경로가 통과하나 — 계약이 실물을 담을 수 있나
  (2) **깨진 입력이 실제로 막히나** — 검증기가 장식이 아닌가
"""

from __future__ import annotations

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from rag.schema.index import IndexedRepresentation, RepresentationKind
from rag.schema.locator import Locator
from rag.schema import (
    Chunk, ElementType, Region, EvaluationResult, IndexedChunk, Lane, Lineage,
    NormalizedElement, Normalization, ParsedArtifact, ParserStatus, Provenance,
    ProvenanceSource, Query, RawDocument, RawPage, ParsedBlock, RetrievalHit,
    RetrievalResult, SourceRole, Span, TokenMeasure, ValidationCheck, ValidationResult,
    ValidationStage, ValidationStatus,
)

# ── 실측 문자열 ───────────────────────────────────────────────────────────
PYPDF_TEXT = (
    "올해 지표는 대외 요인과 투자 부진에도 불구하고 주력 부문 개선에 힘입어\n"
    "완만한 회복세를 보이며 2.0% 수준을 나타낼 전망이다."
)
DEEPDOC_TEXT = (
    "올해지표는대외요인과투자부진에도불구하고주력부문개선에힘입어 완만한회복세를"
    "보이며2.0% 수준을나타낼전망이다."
)
TABLE_HTML = (
    "<table><tr><td>GDP 성장률</td><td>2.0</td><td>1.0(—)</td>"
    "<td>2.0(+0.2)</td><td>1.8(-0.1)</td></tr></table>"
)
SECTION = ["Ⅰ. 개요 및 전망", "2. 부문별 전망", "주요 지표"]


def test_full_chain_with_real_strings() -> None:
    """RawDocument → RetrievalResult 까지 실물로 통과한다."""
    # 층 1 — 파일. 판본은 파일명에서 뽑았다 (C-05 표기 변형 때문에 출처를 남긴다)
    doc = RawDocument(
        document_id="doc-2026-02",
        source_path="source/2026-02_sample-report.pdf",
        source_filename_raw="2026-02_sample-report.pdf",
        content_hash="sha256:b35f5b195515" + "0" * 52,
        mime_type="application/pdf",
        page_count=93,
        edition="2026-02",
        valid_from=date(2026, 2, 1),
        valid_until=date(2026, 5, 31),
        edition_source="filename",
        doc_type="report",
        publisher="sample-publisher",
        ingested_at=datetime(2026, 9, 13, 14, 0),
    )

    # 층 2 — 파서 둘이 같은 문서를 읽는다 (1:N)
    a_prose = ParsedArtifact(
        parsed_id="doc-2026-02::pypdf::v1",
        document_id=doc.document_id,
        parser_id="pypdf", parser_version="5.1.0",
        status=ParserStatus.OK,
        fallback_chain=["pypdf"],
        raw_pages=[RawPage(page_no=7, text=PYPDF_TEXT)],   # blocks=None — 좌표를 못 준다
        outline=[{"level": 2, "title": "2. 거시경제 전망", "page_no": 7}],
    )
    a_table = ParsedArtifact(
        parsed_id="econ-2026-02::deepdoc::v1",
        document_id=doc.document_id,
        parser_id="deepdoc", parser_version="0.17.2",
        status=ParserStatus.OK,
        fallback_chain=["deepdoc"],
        raw_pages=[RawPage(page_no=7, text=DEEPDOC_TEXT, blocks=[
            ParsedBlock(block_type="table", bbox=[72.0, 180.5, 523.0, 340.2], html=TABLE_HTML)
        ])],
    )
    assert a_prose.document_id == a_table.document_id  # 같은 문서, 다른 산출물

    # 층 3 — 융합 + 정규화. 본문 텍스트는 pypdf, 좌표는 deepdoc
    el_prose = NormalizedElement(
        element_id="econ-2026-02::p7::e003",
        document_id=doc.document_id, page_no=7, order_in_page=3,
        element_type=ElementType.PARAGRAPH,
        text=PYPDF_TEXT.replace("경기\n개선세", "경기 개선세"),
        region=Region(locator=Locator(unit="page", index=7), x0=72.0, x1=523.0, top=402.1, bottom=448.9),
        section_path=SECTION,
        provenance=Provenance(
            sources=[
                ProvenanceSource(parsed_id=a_prose.parsed_id, parser_id="pypdf",
                                 role=SourceRole.TEXT),
                ProvenanceSource(parsed_id=a_table.parsed_id, parser_id="deepdoc",
                                 role=SourceRole.LAYOUT),
            ],
            lane=Lane.PROSE,
            selection_rule="paragraph → pypdf (text) + deepdoc (layout)",
        ),
        normalizations=[
            Normalization(rule="dedup_repeated_glyphs", applied=False, note="본문 해당 없음"),
            Normalization(rule="join_hyphen_linebreak", applied=True, changed_chars=1),
        ],
        text_before_normalization=PYPDF_TEXT,
        doc_type="report", edition="2026-02",
    )
    el_table = NormalizedElement(
        element_id="econ-2026-02::p7::e004",
        document_id=doc.document_id, page_no=7, order_in_page=4,
        element_type=ElementType.TABLE, table_html=TABLE_HTML,
        region=Region(locator=Locator(unit="page", index=7), x0=72.0, x1=523.0, top=180.5, bottom=340.2),
        section_path=SECTION,
        provenance=Provenance(
            sources=[ProvenanceSource(parsed_id=a_table.parsed_id, parser_id="deepdoc",
                                      role=SourceRole.TABLE)],
            lane=Lane.TABLE, selection_rule="table → deepdoc",
        ),
        doc_type="report", edition="2026-02",
    )
    # 한 문서에서 두 레인이 살아있다 — G-02 의 양자택일이 깨졌는지 확인하는 자리
    assert {el_prose.provenance.lane, el_table.provenance.lane} == {Lane.PROSE, Lane.TABLE}

    # 층 4 — 청크. 7~8쪽에 걸친다 (스칼라 page 로는 표현 못 하는 경우)
    content = f"[{SECTION[1]} > {SECTION[2]}] {el_prose.text}"
    chunk = Chunk(
        chunk_id="econ-2026-02::c0042", document_id=doc.document_id,
        content=content, content_raw=el_prose.text,
        element_type=ElementType.PARAGRAPH, lane=Lane.PROSE,
        chunker_id="section_aware",
        chunker_config={"target_tokens": 512, "overlap_tokens": 64},
        span=Span(page_start=7, page_end=8, regions=[
            Region(locator=Locator(unit="page", index=7), x0=72.0, x1=523.0, top=402.1, bottom=448.9),
            Region(locator=Locator(unit="page", index=8), x0=72.0, x1=523.0, top=90.0, bottom=122.4),
        ]),
        section_path=SECTION, doc_type="report", edition="2026-02",
        token_measure=TokenMeasure(value=118, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79), char_count=len(content),
        lineage=Lineage(
            raw_document_id=doc.document_id,
            parsed_ids=[a_prose.parsed_id, a_table.parsed_id],
            element_ids=[el_prose.element_id],
            normalization_rules_applied=["join_hyphen_linebreak"],
        ),
    )
    # 표 레인 청크는 같은 스키마인데 설정 축이 다르다 — 이게 레인별 청킹의 뜻
    table_chunk = Chunk(
        chunk_id="econ-2026-02::c0043", document_id=doc.document_id,
        content="[Ⅰ.2 거시경제 전망 표] GDP 성장률 | 2026e): 2.0(+0.2)",
        element_type=ElementType.TABLE, lane=Lane.TABLE,
        chunker_id="table_row",
        chunker_config={"unit": "row", "repeat_header": True},   # target_tokens 없음
        span=Span(page_start=7, page_end=7),
        section_path=SECTION, doc_type="report", edition="2026-02",
        token_measure=TokenMeasure(value=24, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79), char_count=len("[Ⅰ.2 거시경제 전망 표] GDP 성장률 | 2026e): 2.0(+0.2)"),
        lineage=Lineage(raw_document_id=doc.document_id,
                        parsed_ids=[a_table.parsed_id], element_ids=[el_table.element_id]),
    )
    assert "target_tokens" not in table_chunk.chunker_config

    # 층 5 — 색인. 해결된 모델 태그가 들어간다 (D-006)
    ic = IndexedChunk(
        chunk_id=chunk.chunk_id, index_id="econ_v1_bgem3",
        representations=[IndexedRepresentation(
            representation_id="r-raw", kind=RepresentationKind.RAW,
            vector_ref="qdrant://econ_v1/points/42",
            model_id="bge-m3:latest",          # Spec 은 'bge-m3' 였다
            model_digest="sha256:7907646426070047a77", dim=1024,
            source_hash="sha256:abc")],
        sparse_terms_ref="bm25://econ_v1/doc/42",
        filterable={"edition": "2026-02", "doc_type": "report",
                    "element_type": "paragraph", "lane": "prose",
                    "section_root": SECTION[0]},
        indexed_at=datetime(2026, 9, 13, 15, 20),
    )

    # 층 6 — 검색. 버린 판본을 남긴다 (G-15 오답의 원인을 짚는 자리)
    q = Query(query_id="q001", text="2026년 성장률 전망은?", asked_edition="2026-02")
    res = RetrievalResult(
        query_id=q.query_id, experiment_id="EXP-001", run_id="EXP-001.r01",
        query_text=q.text,
        resolved_filters={"edition": "2026-02", "resolved_by": "explicit_year_match",
                          "candidates_rejected": ["2025-08", "2025-11", "2026-05", "2026-08"]},
        hits=[
            RetrievalHit(rank=1, chunk_id=table_chunk.chunk_id, score=0.812,
                         score_breakdown={"dense": 0.774, "sparse": 0.243, "fused": 0.812},
                         content_preview="GDP 성장률 | 2026e): 2.0(+0.2)",
                         span=table_chunk.span, edition="2026-02"),
            RetrievalHit(rank=2, chunk_id=chunk.chunk_id, score=0.701,
                         score_breakdown={"dense": 0.688, "sparse": 0.310, "fused": 0.701},
                         edition="2026-02"),
        ],
        timings_ms={"embed": 41, "dense": 18, "sparse": 7, "fuse": 1, "total": 67},
        stage_counts={"dense_k": 20, "sparse_k": 20, "after_fuse": 10, "after_rerank": None},
    )
    assert res.hits[0].score_breakdown["sparse"] == 0.243   # G-07 을 층에서 짚을 수 있다
    assert len(res.resolved_filters["candidates_rejected"]) == 4
    assert ic.filterable["doc_type"] == "report"

    # 관문 — 층이 아니라 층 사이
    gate = ValidationResult(
        stage=ValidationStage.PARSING, status=ValidationStatus.PASS,
        document_id=doc.document_id,
        checks=[ValidationCheck(check="empty_page_rate", value=0.0, threshold=0.05,
                                comparator="lte", passed=True)],
        checked_at=datetime(2026, 9, 13, 15, 0),
    )
    assert gate.status is ValidationStatus.PASS

    # 층 7 — 자리만. 평가셋이 없다
    ev = EvaluationResult(experiment_id="EXP-001", run_id="EXP-001.r01")
    assert ev.golden_set_id is None and ev.metrics == {}


# ── 검증기가 실제로 막나 — 장식이 아닌지 잰다 ────────────────────────────
def _min_prov(lane: Lane = Lane.PROSE) -> Provenance:
    return Provenance(sources=[ProvenanceSource(parsed_id="x", parser_id="pypdf",
                                                role=SourceRole.TEXT)], lane=lane)


def test_silent_failure_is_blocked() -> None:
    """파서가 조용히 실패하는 경로를 계약이 막는다."""
    with pytest.raises(ValidationError, match="error 가 비었다"):
        ParsedArtifact(parsed_id="x", document_id="d", parser_id="pypdf",
                       parser_version="1", status=ParserStatus.FAILED)
    with pytest.raises(ValidationError, match="빈 출력은 실패다"):
        ParsedArtifact(parsed_id="x", document_id="d", parser_id="pypdf",
                       parser_version="1", status=ParserStatus.OK, raw_pages=[])


def test_typo_in_field_is_rejected() -> None:
    """오타 난 필드를 조용히 무시하지 않는다 — extra='forbid'."""
    with pytest.raises(ValidationError):
        Query(query_id="q", text="x", asked_editon="2026-02")   # edition 오타


def test_normalization_without_original_is_blocked() -> None:
    """정규화를 적용했는데 원문이 없으면 되돌릴 수 없다."""
    with pytest.raises(ValidationError, match="되돌릴 수 없다"):
        NormalizedElement(
            element_id="e", document_id="d", page_no=1, order_in_page=0,
            element_type=ElementType.PARAGRAPH, text="가",
            provenance=_min_prov(),
            normalizations=[Normalization(rule="r", applied=True, changed_chars=3)],
        )


def test_dead_rule_is_caught() -> None:
    """적용했다면서 한 글자도 안 바뀐 규칙은 죽어 있다는 신호다."""
    with pytest.raises(ValidationError, match="규칙이 도는가"):
        Normalization(rule="strip_intra_char_space", applied=True, changed_chars=0)


def test_empty_table_element_is_blocked() -> None:
    """table 인데 HTML 이 없으면 빈 청크가 인덱스로 들어간다 (G-03)."""
    with pytest.raises(ValidationError, match="table_html 이 비었다"):
        NormalizedElement(element_id="e", document_id="d", page_no=1, order_in_page=0,
                          element_type=ElementType.TABLE, provenance=_min_prov(Lane.TABLE))


def test_bbox_page_mismatch_is_blocked() -> None:
    """좌표 페이지가 다르면 하이라이트가 엉뚱한 쪽을 연다."""
    with pytest.raises(ValidationError, match="region surface"):
        NormalizedElement(element_id="e", document_id="d", page_no=7, order_in_page=0,
                          element_type=ElementType.PARAGRAPH, text="가",
                          region=Region(locator=Locator(unit="page", index=8), x0=0, x1=1, top=0, bottom=1),
                          provenance=_min_prov())


def test_duplicate_provenance_role_is_blocked() -> None:
    """같은 role 을 두 파서가 주면 무엇이 채택됐는지 모른다."""
    with pytest.raises(ValidationError, match="role 중복"):
        Provenance(lane=Lane.PROSE, sources=[
            ProvenanceSource(parsed_id="a", parser_id="pypdf", role=SourceRole.TEXT),
            ProvenanceSource(parsed_id="b", parser_id="deepdoc", role=SourceRole.TEXT),
        ])


def test_edition_without_source_is_blocked() -> None:
    """판본 출처를 안 남기면 나중에 검증할 수 없다 (C-04·C-05)."""
    with pytest.raises(ValidationError, match="edition_source"):
        RawDocument(document_id="d", source_path="p", source_filename_raw="f",
                    content_hash="sha256:x", mime_type="application/pdf", edition="2026-02")


def test_rank_gap_is_blocked() -> None:
    """rank 가 1..n 연속이 아니면 Recall@k·MRR 이 조용히 틀린다."""
    with pytest.raises(ValidationError, match="연속이 아니다"):
        RetrievalResult(query_id="q", experiment_id="E", query_text="x",
                        hits=[RetrievalHit(rank=1, chunk_id="a", score=0.5),
                              RetrievalHit(rank=3, chunk_id="b", score=0.4)])


def test_span_bbox_outside_range_is_blocked() -> None:
    with pytest.raises(ValidationError, match="밖이다"):
        Span(page_start=7, page_end=7,
             regions=[Region(locator=Locator(unit="page", index=9), x0=0, x1=1, top=0, bottom=1)])


def test_unindexed_chunk_is_blocked() -> None:
    """dense·sparse 둘 다 없으면 색인된 게 아니다 — 조용히 안 잡히는 청크."""
    with pytest.raises(ValidationError, match="미색인"):
        IndexedChunk(chunk_id="c", index_id="i")


def test_failed_check_cannot_pass() -> None:
    """떨어진 검사가 있는데 status=pass 면 관문이 있으나 마나다."""
    with pytest.raises(ValidationError, match="status=pass"):
        ValidationResult(stage=ValidationStage.NORMALIZATION, status=ValidationStatus.PASS,
                         checks=[ValidationCheck(check="hangul_space_loss_rate", value=0.42,
                                                 threshold=0.05, passed=False)])


def test_judgement_without_threshold_is_blocked() -> None:
    """기준 없이 passed=True 를 적는 것이 가장 위험한 거짓 통과다."""
    with pytest.raises(ValidationError, match="판정할 수 없다"):
        ValidationCheck(check="x", value=None, passed=True)


def test_char_count_mismatch_is_blocked() -> None:
    """손으로 채운 길이가 본문과 어긋나면 청크 통계가 전부 거짓이 된다."""
    with pytest.raises(ValidationError, match="char_count"):
        Chunk(chunk_id="c", document_id="d", content="가나다",
              element_type=ElementType.PARAGRAPH, lane=Lane.PROSE, chunker_id="k",
              span=Span(page_start=1, page_end=1), token_measure=TokenMeasure(value=1, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79), char_count=99,
              lineage=Lineage(raw_document_id="d", parsed_ids=["p"], element_ids=["e"]))


# ── 0.2.0 에서 추가된 두 필드 ─────────────────────────────────────────────
def test_confidence_and_description() -> None:
    """파서가 주는 품질·설명 신호를 담을 수 있다."""
    el = NormalizedElement(
        element_id="e", document_id="d", page_no=1, order_in_page=0,
        element_type=ElementType.FIGURE, text=None,
        provenance=_min_prov(Lane.FIGURE),
        confidence=0.8649,
        description="A bar graph displays increasing values over time.",
        description_source="parser",
    )
    assert el.confidence == 0.8649 and el.description_source == "parser"


def test_description_without_source_is_blocked() -> None:
    """생성문의 출처를 안 적으면 나중에 원문과 구분할 수 없다."""
    with pytest.raises(ValidationError, match="description_source"):
        NormalizedElement(element_id="e", document_id="d", page_no=1, order_in_page=0,
                          element_type=ElementType.FIGURE, provenance=_min_prov(Lane.FIGURE),
                          description="…")


def test_confidence_out_of_range_is_blocked() -> None:
    """파서마다 척도가 다르다 — 0~1 로 정규화해 담는 것을 계약이 강제한다."""
    with pytest.raises(ValidationError, match="정규화"):
        NormalizedElement(element_id="e", document_id="d", page_no=1, order_in_page=0,
                          element_type=ElementType.PARAGRAPH, text="가",
                          provenance=_min_prov(), confidence=95.0)


# ── 0.4.0 축 ⑦ 검색 위상 · 표현 복수 ──────────────────────────────────────
def _min_chunk(**kw):
    base = dict(
        chunk_id="c1", document_id="d", content="가나다",
        element_type=ElementType.PARAGRAPH, lane=Lane.PROSE, chunker_id="flow",
        span=Span(page_start=1, page_end=1), token_measure=TokenMeasure(value=1, method="estimated",
                                   estimator="chars_per_token", chars_per_token=1.79), char_count=3,
        lineage=Lineage(raw_document_id="d", parsed_ids=["p"], element_ids=["e"]))
    base.update(kw)
    return Chunk(**base)


def test_parent_child_topology() -> None:
    """small-to-big 을 표현할 수 있다 — 없으면 잴 수조차 없다."""
    child = _min_chunk(chunk_id="c1", parent_chunk_id="c-parent", level=1)
    assert child.parent_chunk_id == "c-parent"


def test_self_parent_is_blocked() -> None:
    with pytest.raises(ValidationError, match="자기 자신"):
        _min_chunk(chunk_id="c1", parent_chunk_id="c1", level=1)


def test_parent_with_leaf_level_is_blocked() -> None:
    """부모가 있는데 level 0 이면 잎이 아니다."""
    with pytest.raises(ValidationError, match="잎이 아니다"):
        _min_chunk(parent_chunk_id="p", level=0)


def test_generated_representation_needs_source() -> None:
    """요약·질문은 문서에 없는 문장이다 — 생성 출처를 강제한다."""
    with pytest.raises(ValidationError, match="generated_by"):
        IndexedRepresentation(representation_id="r", kind=RepresentationKind.SUMMARY,
                              vector_ref="v", model_id="m", dim=8,
                              source_hash="h", generated=True)


def test_summary_must_be_flagged_generated() -> None:
    with pytest.raises(ValidationError, match="생성물이다"):
        IndexedRepresentation(representation_id="r", kind=RepresentationKind.SUMMARY,
                              vector_ref="v", model_id="m", dim=8, source_hash="h")


def test_multi_representation() -> None:
    """한 청크에 원문·요약·생성질문 벡터를 동시에 담을 수 있다."""
    ic = IndexedChunk(chunk_id="c1", index_id="i", representations=[
        IndexedRepresentation(representation_id="raw", kind=RepresentationKind.RAW,
                              vector_ref="v1", model_id="bge-m3:latest", dim=1024,
                              source_hash="h1"),
        IndexedRepresentation(representation_id="q1", kind=RepresentationKind.QUESTION,
                              vector_ref="v2", model_id="bge-m3:latest", dim=1024,
                              source_hash="h2", generated=True,
                              generated_by="llm/databricks-claude-sonnet-4-5"),
    ])
    assert len(ic.representations) == 2
    assert sum(r.generated for r in ic.representations) == 1
