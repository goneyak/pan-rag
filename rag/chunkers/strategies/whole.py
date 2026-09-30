"""`whole` — 뼈대 노드 하나가 청크 하나. 짧은 문서 · 초록 · 요약 섹션.

**언제 쓰나** — 자르면 손해인 단위가 있다. RAGFlow `paper` 레인이 초록을 안 자르는 것,
`one` 레인이 파일 전체를 한 청크로 두는 것이 같은 이유다(oss-survey O-03).

**상한을 넘어도 안 자른다.** 자르려면 `flow` 나 `recursive` 를 쓰면 된다 —
이 전략을 고른 것 자체가 "자르지 않겠다" 는 선언이다.

**`max_tokens` 기본은 `None`(상한 없음)이다** (D-021 ④). 임베더가 받을 수 있는지는
여기가 아니라 **임베딩 호환성 게이트**가 판정한다. 실측: 이 코퍼스 `whole` 16청크 중
**3건이 게이트에서 FAIL** 했다 — 그 FAIL 이 "전략을 바꿀지" 를 사람이 정하게 만드는 정보다.
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.chunkers.base import (DEFAULT_CHARS_PER_TOKEN, ChunkerBase, span_of,
                               estimate_tokens, estimator_tag)
from rag.chunkers.enrich import compose
from rag.schema.chunk import Chunk, Lineage, content_hash
from rag.schema.element import ElementType, Lane


@registry.register("chunker", "whole")
class WholeChunker(ChunkerBase):
    chunker_id = "whole"

    def chunk(self, elements, structure, node, cfg):
        # **상한 없음이 기본이다** (D-021 ④). `8192` 같은 모델 유래 값을 여기 두지 않는다 —
        # "bge-m3 가 8192 를 받는다" 와 "whole 청크를 8192까지 만드는 게 좋다" 는 다른 말이다.
        # 임베딩 가능 여부는 **임베딩 호환성 게이트**가 판정한다
        raw_max = cfg.get("max_tokens")
        max_tokens = int(raw_max) if raw_max is not None else None
        section_path = cfg.get("section_path") or ([node.title] if node.title else [])

        srcs = [e for e in elements if self._text_of(e).strip()]
        if not srcs:
            return []
        raw = "\n".join(self._text_of(e) for e in srcs).strip()
        content = compose(raw, section_path, context=[])
        cpt = float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        measure = self._measure(content, cpt)
        tokens = measure.value
        first = srcs[0]
        return [Chunk(
            chunk_id=f"{first.document_id}::{node.node_id.split('::')[-1]}::w",
            document_id=first.document_id,
            content=content, content_raw=raw,
            element_type=ElementType.PARAGRAPH,
            lane=self._lane_of(cfg, Lane.PROSE),
            **self._provenance(cfg, node.node_id),
            span=span_of(srcs),
            section_path=list(section_path),
            doc_type=first.doc_type, facets=first.facets,
            valid_from=first.valid_from, valid_until=first.valid_until,
            token_measure=measure, char_count=len(content),
            content_raw_hash=content_hash(raw),
            lineage=Lineage(
                raw_document_id=first.document_id,
                parsed_ids=sorted({s.parsed_id for e in srcs for s in e.provenance.sources}),
                element_ids=[e.element_id for e in srcs],
                normalization_rules_applied=sorted(
                    {n.rule for e in srcs for n in e.normalizations if n.applied}),
            ),
            # ▲ 상한 초과는 **표시만** 한다 — 임베더가 truncate 하는 것을 알고 있어야 한다
            metadata={
                      **({"over_max_tokens": tokens}
                         if max_tokens is not None and tokens > max_tokens else {})},
        )]
