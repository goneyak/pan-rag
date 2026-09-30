"""`flow` — 이어지는 글을 길이로 자른다. 산문 레인.

RAGFlow `manual.py` 에서 가져온 것 셋 (oss-survey O-13):

  ⑤ **병합 하한이 경계를 이긴다** — 하한 미만이면 섹션이 달라도 앞 청크에 붙인다.
     안 넣으면 **제목만 있는 파편 청크가 쏟아진다** (G-03 의 한 원인일 수 있다)
  ⑥ **큰 문단을 안 자른다** — 상한을 넘어도 쪼개지 않는다. 잘라서 의미를 깨느니
     모델이 truncate 하게 둔다. 원본 주석: *"the model layer truncates oversize units"*
  ③ 매칭 실패를 버리지 않는다 — 여기서는 섹션이 없는 요소도 ROOT 아래에서 처리된다

**안 가져온 것** — "최하위 레벨은 경계로 안 쓴다"(O-13 ④).
이 코퍼스 북마크가 전부 평평해서(L0) 뺄 레벨이 없다.
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.chunkers.base import (DEFAULT_CHARS_PER_TOKEN, ChunkerBase, span_of,
                               estimate_tokens, estimator_tag)
from rag.chunkers.enrich import compose
from rag.schema.chunk import Chunk, Lineage, content_hash
from rag.schema.element import ElementType, Lane, NormalizedElement
from rag.structure.base import DocumentStructure, StructureNode


@registry.register("chunker", "flow")
class FlowChunker(ChunkerBase):
    chunker_id = "flow"

    def chunk(self, elements, structure, node, cfg):
        target = int(cfg.get("target_tokens", 512))
        floor = int(cfg.get("min_tokens", 32))          # ⑤ 이 하한이 경계를 이긴다
        ceiling = int(cfg.get("max_tokens", 1024))
        no_split = bool(cfg.get("no_atom_split", True))  # ⑥
        cpt = float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        section_path = cfg.get("section_path") or ([node.title] if node.title else [])

        out: list[Chunk] = []
        buf: list[NormalizedElement] = []
        buf_tokens = 0

        def flush() -> None:
            nonlocal buf, buf_tokens
            if not buf:
                return
            out.append(self._build(buf, node, section_path, cfg))
            buf, buf_tokens = [], 0

        for e in elements:
            t = self._text_of(e)
            if not t.strip():
                continue                                  # 빈 요소는 청크가 안 된다
            n = estimate_tokens(t, cpt)

            if no_split and n > ceiling and not buf:
                # ⑥ 혼자서 상한을 넘는 문단 — **쪼개지 않고 통째로 한 청크**
                buf, buf_tokens = [e], n
                flush()
                continue

            if buf and buf_tokens + n > target and buf_tokens >= floor:
                flush()                                   # 목표를 넘고 하한도 넘었다 → 끊는다
            buf.append(e)
            buf_tokens += n

        flush()
        return out

    def _build(self, group: list[NormalizedElement], node: StructureNode,
               section_path: list[str], cfg: dict[str, Any]) -> Chunk:
        raw = "\n".join(self._text_of(e) for e in group).strip()
        content = compose(raw, section_path, context=[])   # flow 는 보강 없이 제목만
        boxes = [e.region for e in group if e.region is not None]
        first = group[0]
        return Chunk(
            # ▲ `p{n}` 은 **옛 표기**다 — "쪽" 이 아니라 unit 단위 순번(슬라이드·시트도 여기), 없으면 `x`.
            # 형식을 바꾸면 frozen 청크 id 가 바뀐다 — `element_id` 의 `::p{n}::` 와 같은 호환 (P-065 ①)
            chunk_id=f"{first.document_id}::{node.node_id.split('::')[-1]}::c{first.order_in_page:04d}p{first.page_no or 'x'}",
            document_id=first.document_id,
            content=content, content_raw=raw,
            element_type=ElementType.PARAGRAPH,
            lane=self._lane_of(cfg, Lane.PROSE),
            **self._provenance(cfg, node.node_id),
            span=span_of(group, boxes),
            section_path=list(section_path),
            doc_type=first.doc_type, facets=first.facets,
            valid_from=first.valid_from, valid_until=first.valid_until,
            token_measure=self._measure(content, float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))),
            char_count=len(content), content_raw_hash=content_hash(raw),
            lineage=Lineage(
                raw_document_id=first.document_id,
                parsed_ids=sorted({s.parsed_id for e in group for s in e.provenance.sources}),
                element_ids=[e.element_id for e in group],
                normalization_rules_applied=sorted(
                    {n.rule for e in group for n in e.normalizations if n.applied}),
            ),
            metadata={},
        )
