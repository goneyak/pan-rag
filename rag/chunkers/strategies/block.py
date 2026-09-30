"""`block` — 덩어리 하나가 청크 하나. 표 · 그림 · 슬라이드 · 영역 레인.

**실측으로 정한 것** (figure-readout F-03): 이 코퍼스 표는 최대 2,948자 · 45행이다.
**쪼갤 필요가 없다.** 행으로 쪼개면 헤더와 값이 갈려 `2.0(+0.2)` 이 무슨 지표인지 잃는다.
상한을 넘을 때만 `record` 전략으로 넘긴다 — 그건 아직 안 만들었다.

**맥락 보강이 본체다** — 도표는 떼어놓으면 의미가 없다 (enrich.py).
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.chunkers.base import (DEFAULT_CHARS_PER_TOKEN, ChunkerBase, span_of,
                               estimate_tokens, estimator_tag)
from rag.chunkers.enrich import compose, resolve_context
from rag.schema.chunk import Chunk, Lineage, content_hash
from rag.schema.element import ElementType, Lane, NormalizedElement
from rag.structure.base import StructureNode


@registry.register("chunker", "block")
class BlockChunker(ChunkerBase):
    chunker_id = "block"

    #: 🔴 2026-09-17 에 **3 으로 올렸다** — ② `context_scope` 추가 + 좌표 없는 포맷에서
    #: `find_context` 호출 차단, ③ `no_raw_content` 표시 제거(축 ⑥ 으로 옮겼다).
    #: 🔴 2026-09-29 **4** — P0-5: 좌표 없으면 읽기 순서 인접으로 맥락을 붙인다(`context_scope="order"`).
    #: 좌표 있는 문서(R4)는 청크 내용이 안 바뀐다 — 판만 오른다
    #: 로직이 바뀌면 판을 올린다 — 안 올리면 바뀐 코드가 **옛 캐시에 히트한다** (D-022 ③)
    #: 2026-09-29 **5** — P0-6 ⑥a: `<br>` 를 셀 안 구분자로(`table_text.INTRACELL_SEP`). `<br>` 든 표 청크 내용이 바뀐다
    #: 2026-09-29 **6** — P0-6 ⑥b: `<caption>` 이 직렬화 첫 줄 `[caption] …` 로 든다(caption 없는 표는 불변)
    version = "6"

    #: 이 전략이 다루는 유형 → 레인
    LANE_OF = {ElementType.TABLE: Lane.TABLE, ElementType.FIGURE: Lane.FIGURE}

    def chunk(self, elements, structure, node, cfg):
        max_chars = int(cfg.get("max_chars", 3000))
        attach = bool(cfg.get("attach_context", True))
        pool = cfg.get("context_pool") or []      # 같은 쪽의 caption·footnote 후보
        section_path = cfg.get("section_path") or ([node.title] if node.title else [])
        gap = float(cfg.get("context_max_gap", 120.0))
        order_distance = int(cfg.get("context_order_distance", 1))

        out: list[Chunk] = []
        for e in elements:
            raw = self._text_of(e)
            # P0-5 — 좌표가 있으면 bbox, 없으면 읽기 순서. **무엇으로 쟀는지**를 `context_scope` 에 남긴다.
            # `[실측 2026-09-17]` 전엔 bbox 하나뿐이라 좌표 없는 포맷에서 조용히 빈 목록이었다
            if attach:
                ctx, scope = resolve_context(e, pool, max_gap=gap, order_distance=order_distance)
            else:
                ctx, scope = [], "off"
            content = compose(raw, section_path, ctx)
            if not content.strip():
                continue      # 로고·장식. **버리는 게 아니라 청크가 안 될 뿐이다** —
                              # 색인 여부 판단은 축 ⑥(eligibility)이고 여기가 아니다
            # 🔴 **위 가드는 실물에서 한 번도 발동하지 않는다** `[실측 2026-09-17]` —
            # `compose` 가 breadcrumb `[섹션경로]` 를 항상 앞에 붙이므로 `content` 는
            # 절대 비지 않는다. 실측 280청크 중 **7개가 원문 없이 색인됐고**, 그 중
            # `e5` 는 가드가 잡았어야 할 로고였다(`content='[test_corpus_1]'`).
            # **여기서 걸러버리지 않는다** — 그 7개는 `description`(VLM 생성문)을 가진
            # figure 이고 §3 이 살린다. 판정은 축 ⑥(`representations/rules.py`)이 한다.
            # ▲ 한때 `metadata["no_raw_content"]` 표시를 남겼는데 **걷어냈다** (P-014 개정):
            # 적격성이 `content_raw` 에서 직접 판정하므로 **읽는 쪽이 없는 중복 상태**였다
            over = len(raw) > max_chars    # ▲ 상한 초과는 표시만 한다 — 자르지 않는다. 긴 표는 `table_chunker=record|both` 로 행 단위 청크를 만든다
            boxes = [r for r in ([e.region] + [c.region for c in ctx]) if r is not None]
            out.append(Chunk(
                # ▲ **element_id 의 꼬리가 문서 안에서 유일하다고 가정한다** — 층 3 의 계약이다
                # (`rag/normalize/build.py` 의 `serial`). 깨지면 청크가 조용히 뭉개진다
                chunk_id=f"{e.document_id}::{e.element_id.split('::')[-1]}",
                document_id=e.document_id,
                content=content, content_raw=raw,
                element_type=e.element_type,
                lane=self._lane_of(cfg, self.LANE_OF.get(e.element_type, Lane.PROSE)),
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
                metadata={
                          "context_element_count": len(ctx),
                          # 못 쟀으면 못 쟀다고 남긴다 — 0 과 구분이 안 되면 진단이 죽는다
                          "context_scope": scope,
                          **({"over_max_chars": len(raw)} if over else {})},
            ))
        return out
