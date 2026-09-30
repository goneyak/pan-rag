"""`description` — 도표의 **생성 설명문**을 검색 대상으로 만든다. §3 의 첫 부품.

🔴 **왜 필요한가** `[실측 2026-09-17]` — 실물 280청크 중 **7개가 원문 없이 색인된다.**
그림은 원문 텍스트가 없고 파서의 VLM 설명만 있는데, `_text_of()` 가 `description` 을
안 쓰므로 **생성 설명이 검색으로 못 간다.** 그 7개는 색인에 들어가서도 아무것도 못 찾게 한다.

**`_text_of()` 를 고치지 않은 이유** — 그 판단이 옳다 (D-015). `description` 을 본문에
합치면 **생성문이 원문인 척하고**, 그 청크가 검색되면 *"문서에 이렇게 쓰여 있다"* 고
인용하게 된다. 실측: 박스플롯을 "Two line graphs" 라고 한 파서가 있다.
⇒ 답은 합치는 것이 아니라 **별도 표현**이고, 그 표현은 **생성물이라고 표시된 채** 산다.

▲ **여기서 새로 지어내지 않는다.** 파서가 이미 준 `description` 을 옮길 뿐이라
`execution_class` 는 `DETERMINISTIC` 이다. LLM 을 부르는 enricher 가 생기면 그것이 올린다.
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.representations.base import EnricherBase
from rag.schema.chunk import Chunk, config_hash
from rag.schema.element import NormalizedElement
from rag.schema.representation import ChunkRepresentation, RepresentationKind


@registry.register("enricher", "description")
class DescriptionEnricher(EnricherBase):
    enricher_id = "description"
    version = "1"

    def enrich(self, chunks: list[Chunk],
               elements: dict[str, NormalizedElement],
               config: dict[str, Any]) -> list[ChunkRepresentation]:
        only_when_empty = bool(config.get("only_when_body_empty", True))
        # ▲ 기본이 **본문이 빈 청크에만** 인 이유 — 본문이 있는 도표에 설명까지 색인하면
        # 같은 청크가 두 벌로 걸려 **검색 결과가 자기 자신과 경쟁한다.** 재보고 켠다
        min_chars = int(config.get("min_chars", 1))
        cfg_hash = config_hash({"only_when_body_empty": only_when_empty,
                                "min_chars": min_chars})

        out: list[ChunkRepresentation] = []
        for c in chunks:
            if only_when_empty and (c.content_raw or "").strip():
                continue
            for eid in c.lineage.element_ids:
                e = elements.get(eid)
                if e is None or not (e.description or "").strip():
                    continue
                if len((e.description or "").strip()) < min_chars:
                    continue
                # 🔴 `description_source` 는 스키마가 **필수로 강제한다**
                # (`element.py` 의 `_description_needs_source`). 없으면 여기 올 수 없다
                out.append(ChunkRepresentation(
                    chunk_id=c.chunk_id,
                    representation_id=f"{c.chunk_id}::rep::description::{eid.split('::')[-1]}",
                    kind=RepresentationKind.DESCRIPTION,
                    text=(e.description or "").strip(),
                    generated=True,
                    generated_by=e.description_source,
                    # 🔴 **인용은 원본 element 를 가리킨다** — 생성문이 검색에 걸려도
                    # "문서 어디" 는 원본 figure 다
                    source_element_ids=[eid],
                    enricher_id=self.enricher_id,
                    enricher_version=self.version,
                    config_hash=cfg_hash))
        return out
