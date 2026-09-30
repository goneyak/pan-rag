"""`adjacent_merge` — 노드 경계에 남은 파편을 다음 청크에 붙인다. D-020 둘째 부품.

**실측된 실패에 맞춰 만든 것이다** (2026-09-14, 2026-08 판):

    [prose] 11tok  '[1. 주요 여건 점검]\\n1. 주요 여건 점검'
    [prose] 10tok  '[2. 거시경제 전망]\\n2. 거시경제 전망'
    [prose] 13tok  '[3. 전망의 리스크 평가]\\n3. 전망의 리스크 평가'

**제목만 있는 청크**다. `flow` 에 병합 하한(32토큰)이 있는데도 남았다 —
**청커를 `node` 단위로 부르기 때문**이다. 제목만 있는 노드는 그 안에서 붙일 상대가 없다.
`chunkers/base.py` 가 *"경계를 넘어야 할 때는 호출부가 정한다"* 고 해둔 자리를 여기가 맡는다.

▲ **`min_tokens` 가 청커 안에 있어도 호출 경계가 node 면 node 간 파편을 못 푼다** —
D-020 이 정제를 따로 가른 이유가 실물에서 증명된 것이다.

**앞이 아니라 다음에 붙이는 이유** — 파편이 대개 **섹션 제목**이다.
앞 청크에 붙이면 새 섹션의 제목이 **이전 섹션 내용 안에 들어간다.**

**overlap 과 정반대로 가는 곳** — `span`·`lineage` 를 **합친다.**
overlap 은 꼬리를 *빌린* 것이라 안 건드렸고, 여기는 그 내용을 실제로 *담았다*.
근거 추적의 원칙은 "이 청크가 실제로 무엇을 담고 있나" 다.

**v1 이 좁은 이유** — "짧으면 아무 이웃에나 붙이는 범용 머저" 로 만들면
정규화·적격성(축 ⑥) 문제까지 이게 먹어버린다. 실측된 실패 하나만 푼다.
같은 판본의 figure 파편(`정기민물가` · `GDP결률`)은 **오독 문제이지 병합 문제가 아니다** —
여기서 안 건드린다.
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.chunkers.base import DEFAULT_CHARS_PER_TOKEN, estimate_tokens, estimator_tag
from rag.refiners.base import RefinerBase
from rag.schema.chunk import Chunk, Lineage, Span, TokenMeasure, content_hash
from rag.schema.element import Lane


@registry.register("refiner", "adjacent_merge")
class AdjacentMergeRefiner(RefinerBase):
    refiner_id = "adjacent_merge"
    version = "1"
    requires_order = True      # 파편을 **다음 청크**에 붙인다 — 순서가 틀리면 남의 섹션에 붙는다
    requires_content_raw = True  # 보강 breadcrumb 중복을 피하려면 **원문**이 필요하다

    def refine(self, chunks: list[Chunk], config: dict[str, Any]) -> list[Chunk]:
        floor = int(config.get("min_tokens", 32))
        lanes = {Lane(v) for v in config.get("lanes", ["prose"])}
        cpt = float(config.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        if floor <= 0 or not chunks:
            return chunks
        self._require_order(chunks)        # 실행 전에 막는다 (D-022 ①)
        self._require_content_raw(chunks)  # 폴백 없이 계약을 믿는다

        # **뒤에서부터 순회한다** — 파편이 연달아 있어도 한 번에 접힌다.
        # 앞에서부터 가면 파편+파편이 남아 두 번 돌려야 한다
        out: list[Chunk] = []
        for c in reversed(chunks):
            if (c.token_count < floor and c.lane in lanes and out
                    and self._mergeable(c, out[0])):
                out[0] = self._merge(c, out[0], cpt, config)
                continue
            out.insert(0, c)
        return out

    # ── 판정 ────────────────────────────────────────────────────────────
    @staticmethod
    def _mergeable(frag: Chunk, nxt: Chunk) -> bool:
        """붙일 수 있나. **하나라도 어긋나면 억지로 합치지 않고 그대로 남긴다.**

        `section_path` + `structure_node_id` 동일을 요구하는 것이 **오병합을
        구조적으로 막는다** — 설정이 아니라 규칙이라 끌 수 없다.
        """
        return (frag.document_id == nxt.document_id
                and frag.lane == nxt.lane                # 표·그림과 안 섞인다
                and frag.section_path == nxt.section_path
                # 🔴 **제목 문자열이 우연히 같은 다른 노드를 합치지 않는다.**
                # 이 정제의 목적은 *같은 구조 단위 안의* 파편 복구다
                and frag.structure_node_id == nxt.structure_node_id
                and frag.parent_chunk_id is None and nxt.parent_chunk_id is None
                and frag.level == nxt.level)             # 위상이 다르면 안 건드린다

    # ── 병합 ────────────────────────────────────────────────────────────
    def _merge(self, frag: Chunk, nxt: Chunk,
               cpt: float = DEFAULT_CHARS_PER_TOKEN,
               config: dict[str, Any] | None = None) -> Chunk:
        """`frag` 를 `nxt` 앞에 넣는다. **정체는 `nxt` 가 유지한다** (chunk_id 포함).

        **`content` 에 `frag.content` 가 아니라 `frag.content_raw` 를 쓴다** —
        둘 다 같은 `section_path` 라 보강 breadcrumb 가 동일하고, 그대로 합치면
        `[1. 주요 여건 점검]` 이 두 번 들어간다. 같은 경로이므로 **정보 손실은 없다.**
        """
        # 폴백하지 않는다 — 관문이 `content_raw` 존재를 이미 보장했다
        f_raw = frag.content_raw.strip()
        n_raw = nxt.content_raw.strip()
        content = f"{f_raw}\n{nxt.content}"
        raw = f"{f_raw}\n{n_raw}"

        # unit 이 다르면 min/max 가 뜻을 잃는다 — 쪽 3 과 슬라이드 3 은 같은 3 이 아니다
        if frag.span.unit != nxt.span.unit:
            raise ValueError(
                f"{frag.chunk_id}+{nxt.chunk_id}: unit 이 다른 청크는 병합하지 않는다 "
                f"({frag.span.unit} vs {nxt.span.unit})")
        starts = [p for p in (frag.span.page_start, nxt.span.page_start) if p is not None]
        ends = [p for p in (frag.span.page_end, nxt.span.page_end) if p is not None]
        refs = [r for r in (frag.span.external_ref, nxt.span.external_ref) if r]
        span = Span(
            unit=nxt.span.unit,
            page_start=min(starts) if starts else None,
            page_end=max(ends) if ends else None,
            external_ref="|".join(refs) if refs and not starts else None,
            regions=[*frag.span.regions, *nxt.span.regions],
        )
        lin = Lineage(
            raw_document_id=nxt.lineage.raw_document_id,
            parsed_ids=sorted({*frag.lineage.parsed_ids, *nxt.lineage.parsed_ids}),
            element_ids=[*frag.lineage.element_ids, *nxt.lineage.element_ids],
            normalization_rules_applied=sorted({
                *frag.lineage.normalization_rules_applied,
                *nxt.lineage.normalization_rules_applied}),
        )
        return self._rebuild(
            nxt,
            content=content, content_raw=raw,
            span=span, lineage=lin,
            # **순서는 `min()`** — 앞 조각이 앞에 왔으므로 (D-022 ①)
            document_order=min(frag.document_order, nxt.document_order),
            token_measure=TokenMeasure(value=estimate_tokens(content, cpt),
                                       method="estimated", estimator="chars_per_token",
                                       chars_per_token=cpt),
            char_count=len(content),
            content_raw_hash=content_hash(raw),
            refinement_history=self._history(
                nxt, config or {},
                merged_chunk_id=frag.chunk_id,   # 사라진 id 를 남긴다 — 추적이 끊기면 안 된다
                merged_tokens=frag.token_measure.value,
            ),
        )
