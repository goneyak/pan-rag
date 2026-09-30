"""`record` — 반복 레코드 하나가 청크 하나. 표의 행 · QA 쌍 · 폼 항목.

**조사에서 나온 빈칸을 메운다** (segmentation-survey 3번 "표 A") — 요약형 질문은
표 전체가, **특정 값 질문은 행 단위가** 유리하다. 우리는 지금까지 전체만 갖고 있었고,
그 판단 근거는 **크기(최대 2,948자)였지 질문 유형이 아니었다.**

🔴 **헤더를 각 행에 붙이는 것이 본체다.** 안 붙이면 `2.0 (+0.2)` 이 무슨 지표인지
알 수 없다 — `block` 이 표를 안 쪼갠 이유가 그것이었고, 쪼개려면 그 손실을 메워야 한다.

**`block` 을 대체하지 않는다.** 둘 다 색인해서 경쟁시키는 것이 "표 A(multi-scale)" 이고,
행으로 검색해 표 전체를 돌려주는 것은 **축 ⑦(small-to-big)** 이라 여기가 아니다.

▲ **HTML 을 정규식으로 판다.** 파서가 주는 표는 단순한 `<tr><td>` 구조라 지금은 되지만,
중첩 표·`rowspan` 이 오면 깨진다. **실물에서 그런 표가 나오면 파서를 봐야 한다.**
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.chunkers.base import (DEFAULT_CHARS_PER_TOKEN, ChunkerBase, span_of,
                               estimate_tokens, estimator_tag)
from rag.chunkers.enrich import compose, resolve_context
from rag.chunkers.table_text import CAPTION_PREFIX, parse_rows, serialize_row, table_caption
from rag.schema.chunk import Chunk, Lineage, content_hash
from rag.schema.element import ElementType, Lane

# **표 파싱은 여기 없다** — `table_text` 가 정본이다. `block` 과 같은 규칙을 써야
# 두 전략 비교가 입도 차이만 남는다


@registry.register("chunker", "record")
class RecordChunker(ChunkerBase):
    chunker_id = "record"
    #: 2026-09-29 **2** — P0-5: 좌표 없으면 읽기 순서로 맥락을 붙이고 `context_scope` 를 남긴다.
    #: 좌표 있는 문서(R4)는 청크 내용이 안 바뀐다 — 판만 오른다
    version = "4"   # 2026-09-29 P0-6 ⑥a `<br>` 셀 안 구분자 · ⑥b caption 을 헤더로

    def chunk(self, elements, structure, node, cfg):
        attach = bool(cfg.get("attach_context", True))
        pool = cfg.get("context_pool") or []
        gap = float(cfg.get("context_max_gap", 120.0))
        repeat_header = bool(cfg.get("repeat_header", True))
        min_cells = int(cfg.get("min_cells", 1))      # 빈 행·구분선 제거
        section_path = cfg.get("section_path") or ([node.title] if node.title else [])

        out: list[Chunk] = []
        for e in elements:
            rows = self._rows(e.table_html or "")
            ctx, scope = resolve_context(e, pool, max_gap=gap) if attach else ([], "off")   # P0-5
            if not rows:
                # **표가 아니거나 못 판 것은 통째로 한 청크**. 조용히 버리지 않는다
                rows = [(None, (e.text or "").strip())] if (e.text or "").strip() else []
            header, body = self._split_header(rows)
            # ⑥b — caption 은 표의 일부. 행마다 헤더를 반복하듯 caption 도 헤더 앞에 붙인다
            if (cap := table_caption(e.table_html or "")):
                header = f"{CAPTION_PREFIX}{cap}" + (f"\n{header}" if header else "")
            for i, (_, line) in enumerate(body):
                if len(line.split(" | ")) < min_cells or not line.strip():
                    continue
                # 🔴 **헤더 반복은 보강이지 원문이 아니다** — `content_raw` 는 **행 자체**다.
                # 가공본을 넣으면 `repeat_header` 를 끄고 켤 때 `content_raw_hash` 가 달라져
                # "같은 행인가" 를 못 본다 (캐시·dedup·근거 대조가 전부 여기 걸린다)
                head = f"{header}\n" if (repeat_header and header) else ""
                content = compose(f"{head}{line}", section_path, ctx)
                if not content.strip():
                    continue
                out.append(self._build(e, node, section_path, ctx, content, line, i, cfg, scope))
        return out

    # ── HTML → 행 ───────────────────────────────────────────────────────
    @staticmethod
    def _rows(table_html: str) -> list[tuple[bool, str]]:
        """`(헤더행인가, "셀 | 셀 | 셀")` 목록. **정본(`table_text`)을 쓴다.**"""
        return [(is_h, serialize_row(cells)) for is_h, cells in parse_rows(table_html)]

    @staticmethod
    def _split_header(rows: list[tuple[bool, str]]) -> tuple[str, list[tuple[bool, str]]]:
        """헤더행을 뽑는다. `<th>` 가 없으면 **첫 행을 헤더로 보지 않는다** —
        추측으로 헤더를 정하면 첫 데이터 행이 조용히 사라진다."""
        heads = [r for h, r in rows if h]
        body = [(h, r) for h, r in rows if not h]
        return ("\n".join(heads), body if heads else rows)

    # ── 조립 ────────────────────────────────────────────────────────────
    def _build(self, e, node, section_path, ctx, content, raw, i, cfg, scope: str = "bbox") -> Chunk:
        boxes = [r for r in ([e.region] + [c.region for c in ctx]) if r is not None]
        return Chunk(
            chunk_id=f"{e.document_id}::{e.element_id.split('::')[-1]}::row{i:03d}",
            document_id=e.document_id,
            content=content, content_raw=raw,
            element_type=e.element_type,
            lane=self._lane_of(cfg, Lane.TABLE),
            **self._provenance(cfg, node.node_id),
            span=span_of([e], boxes),
            section_path=list(section_path),
            doc_type=e.doc_type, facets=e.facets,
            valid_from=e.valid_from, valid_until=e.valid_until,
            token_measure=self._measure(content, float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))),
            char_count=len(content), content_raw_hash=content_hash(raw),
            lineage=Lineage(
                raw_document_id=e.document_id,
                parsed_ids=[s.parsed_id for s in e.provenance.sources],
                element_ids=[e.element_id] + [c.element_id for c in ctx],
                normalization_rules_applied=sorted({n.rule for n in e.normalizations if n.applied}),
            ),
            metadata={"row_index": i,
                      "context_element_count": len(ctx), "context_scope": scope},
        )
