"""`recursive` — 구분자 우선순위로 재귀 분할한다. 산문 레인.

**`flow` 와 무엇이 다른가** — `flow` 는 **요소를 원자로 본다**(요소 안은 절대 안 자른다).
`recursive` 는 요소가 상한을 넘으면 **안쪽까지 들어가 자른다.** 그래서
`no_atom_split` 을 끈 것과 같은 자리인데, 끊는 위치를 크기가 아니라
**구분자 우선순위**가 정한다는 점이 다르다.

    문단(\\n\\n) → 줄(\\n) → 문장(다. / . ? !) → 어절(공백) → 글자

▲ **한국어 문장 끝을 정규식으로 잡는다.** `습니다.` · `이다.` 같은 종결형과
`1.` 같은 번호가 구분이 안 되는 경우가 있다 — 소수점·번호 앞뒤를 보는 예외를 넣었지만
**전수로 확인하지 않았다.** 문장 분할기를 붙이면 그때 교체한다.

**왜 만들어 두나** — 2026년 2차 출처들이 공통으로 "기본값" 으로 드는 전략이라
**비교 기준선**이 된다. 우리 `flow` 가 이보다 나은지는 검색을 붙여야 안다.
"""

from __future__ import annotations

import re
from typing import Any

from rag import registry
from rag.chunkers.base import (DEFAULT_CHARS_PER_TOKEN, ChunkerBase, span_of,
                               estimate_tokens, estimator_tag)
from rag.chunkers.enrich import compose
from rag.schema.chunk import Chunk, Lineage, content_hash
from rag.schema.element import ElementType, Lane, NormalizedElement

#: 우선순위대로 시도한다. 마지막 `""` 는 **글자 단위** — 여기까지 오면 어쩔 수 없이 끊는다
DEFAULT_SEPARATORS = ("\n\n", "\n", "다. ", ". ", "? ", "! ", " ", "")

# 소수점·번호를 문장 끝으로 오인하는 것을 줄인다 (`3.5%` · `1. 서론`)
_NUMERIC_DOT = re.compile(r"\d\.\s*\d|^\s*\d+\.\s")


@registry.register("chunker", "recursive")
class RecursiveChunker(ChunkerBase):
    chunker_id = "recursive"

    def chunk(self, elements, structure, node, cfg):
        target = int(cfg.get("target_tokens", 512))
        floor = int(cfg.get("min_tokens", 32))
        seps = tuple(cfg.get("separators", DEFAULT_SEPARATORS))
        cpt = float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        section_path = cfg.get("section_path") or ([node.title] if node.title else [])

        # (조각 텍스트, 그 조각이 온 요소) — 요소 추적이 끊기면 lineage 가 거짓이 된다
        pieces: list[tuple[str, NormalizedElement]] = []
        for e in elements:
            t = self._text_of(e)
            if not t.strip():
                continue
            for p in self._split(t, target, seps, cpt):
                pieces.append((p, e))

        # 조각을 target 까지 다시 병합한다 — 쪼개기만 하면 파편이 쏟아진다
        out: list[Chunk] = []
        buf: list[tuple[str, NormalizedElement]] = []
        buf_tokens = 0
        idx = 0
        for p, e in pieces:
            n = estimate_tokens(p, cpt)
            if buf and buf_tokens + n > target and buf_tokens >= floor:
                out.append(self._build(buf, node, section_path, cfg, idx)); idx += 1
                buf, buf_tokens = [], 0
            buf.append((p, e))
            buf_tokens += n
        if buf:
            out.append(self._build(buf, node, section_path, cfg, idx))
        return out

    # ── 재귀 분할 ───────────────────────────────────────────────────────
    def _split(self, text: str, target: int, seps: tuple[str, ...],
               cpt: float = DEFAULT_CHARS_PER_TOKEN) -> list[str]:
        """`target` 이하가 될 때까지 구분자를 낮춰 가며 쪼갠다."""
        if estimate_tokens(text, cpt) <= target or not seps:
            return [text]
        sep, rest = seps[0], seps[1:]
        parts = self._cut(text, sep)
        if len(parts) == 1:
            return self._split(text, target, rest, cpt)  # 이 구분자로는 안 갈렸다 → 다음 것
        out: list[str] = []
        for p in parts:
            if not p.strip():
                continue
            out.extend([p] if estimate_tokens(p, cpt) <= target
                       else self._split(p, target, rest, cpt))
        return out

    @staticmethod
    def _cut(text: str, sep: str) -> list[str]:
        """구분자로 가르되 **구분자를 조각 끝에 남긴다** — 문장부호가 사라지면 의미가 바뀐다."""
        if sep == "":
            return list(text)
        toks = text.split(sep)
        parts, buf = [], ""
        for i, tok in enumerate(toks):
            last = i == len(toks) - 1
            # 🔴 **마지막 조각에는 구분자를 안 붙인다** — 원문에 없던 것이 생긴다
            cand = buf + tok + ("" if last else sep)
            # 소수점·번호 오인이면 끊지 않고 이어붙인다
            if not last and sep in (". ", "다. ") and _NUMERIC_DOT.search(tok[-3:] + sep):
                buf = cand
                continue
            parts.append(cand)
            buf = ""
        return [p for p in parts if p]

    # ── 조립 ────────────────────────────────────────────────────────────
    def _build(self, group, node, section_path, cfg, idx: int) -> Chunk:
        raw = "".join(p for p, _ in group).strip()
        content = compose(raw, section_path, context=[])
        els = list(dict.fromkeys(e.element_id for _, e in group))   # 순서 유지 중복 제거
        srcs = [e for _, e in group]
        first = srcs[0]
        return Chunk(
            chunk_id=f"{first.document_id}::{node.node_id.split('::')[-1]}::r{idx:04d}",
            document_id=first.document_id,
            content=content, content_raw=raw,
            element_type=ElementType.PARAGRAPH,
            lane=self._lane_of(cfg, Lane.PROSE),
            **self._provenance(cfg, node.node_id),
            span=span_of(srcs),
            section_path=list(section_path),
            doc_type=first.doc_type, facets=first.facets,
            valid_from=first.valid_from, valid_until=first.valid_until,
            token_measure=self._measure(content, float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))),
            char_count=len(content), content_raw_hash=content_hash(raw),
            lineage=Lineage(
                raw_document_id=first.document_id,
                parsed_ids=sorted({s.parsed_id for e in srcs for s in e.provenance.sources}),
                element_ids=els,
                normalization_rules_applied=sorted(
                    {n.rule for e in srcs for n in e.normalizations if n.applied}),
            ),
            metadata={},
        )
