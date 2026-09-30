"""`overlap` — 앞 청크의 꼬리를 다음 청크 앞에 붙인다. D-020 의 첫 부품.

**왜 필요한가** — 경계에 걸친 문장은 어느 쪽 청크에서도 온전하지 않다.
"2026년 성장률은 / 1.8% 로 전망된다" 가 갈리면 "2026년 성장률" 질의가
숫자를 못 데려온다. 겹침은 그 손실을 보험처럼 메운다.

▲ **이 코퍼스에서 효과가 있는지 안 쟀다.** 검색이 붙기 전에는 잴 수 없다.
지금 만드는 이유는 **검색이 붙는 순간 바로 돌릴 레버**를 준비하는 것이고,
나중에 만들면 그때까지 쌓은 정제 캐시를 버려야 하기 때문이다 (D-020).

**안 하는 것 넷** — 이유가 각각 다르다:

1. **`span` 을 안 넓힌다.** 겹침은 검색용이지 **근거가 아니다.**
   페이지 범위를 넓히면 인용·하이라이트가 엉뚱한 쪽을 연다
2. **`content_raw` 를 안 건드린다.** 원문으로 되돌려 비교할 수 있어야 한다 (D-018)
3. **`lineage` 를 안 건드린다.** 꼬리를 빌려온 것이지 그 요소를 이 청크가 담은 게 아니다
4. **표·그림 레인에 안 붙인다.** 앞 청크 꼬리가 표 안에 들어가면 의미가 깨진다
"""

from __future__ import annotations

import re
from typing import Any

from rag import registry
from rag.chunkers.base import DEFAULT_CHARS_PER_TOKEN, estimate_tokens, estimator_tag
from rag.refiners.base import RefinerBase
from rag.schema.chunk import Chunk, TokenMeasure, content_hash
from rag.schema.element import Lane

#: 꼬리를 자를 때 스냅할 경계. 뒤에서부터 찾는다 — 문장 중간을 끊으면 겹침이 노이즈가 된다
_BOUNDARY = re.compile(r"[.!?。」』\n]\s*|\s")


@registry.register("refiner", "overlap")
class OverlapRefiner(RefinerBase):
    refiner_id = "overlap"
    version = "1"
    requires_order = True      # 앞 청크의 꼬리를 가져온다 — 순서가 틀리면 엉뚱한 꼬리가 붙는다
    requires_content_raw = True  # 꼬리는 **원문**에서 뜬다 — content 를 쓰면 겹침이 전파된다

    def refine(self, chunks: list[Chunk], config: dict[str, Any]) -> list[Chunk]:
        n_tokens = int(config.get("overlap_tokens", 0))
        if n_tokens <= 0:
            return chunks                      # 꺼져 있다. **원본을 그대로 돌려준다**
        self._require_order(chunks)        # 실행 전에 막는다 (D-022 ①)
        self._require_content_raw(chunks)  # 폴백 없이 계약을 믿는다

        # 어느 레인에 붙이나. 기본은 산문만 — 표·그림에는 무의미하다
        lanes = {Lane(v) for v in config.get("lanes", ["prose"])}
        # 섹션이 바뀌어도 붙이나. 기본은 안 붙인다 —
        # 다른 주제의 꼬리는 보험이 아니라 오염이다
        cross_section = bool(config.get("cross_section", False))
        # 토큰→문자 환산. **추정식이 가짜라는 것을 설정에 남긴다** (chunkers/base.py ▲)
        cpt = float(config.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN))
        max_chars = int(n_tokens * cpt)

        out: list[Chunk] = []
        prev: Chunk | None = None
        for c in chunks:
            if (prev is not None
                    and c.lane in lanes and prev.lane in lanes
                    and c.document_id == prev.document_id
                    and (cross_section or c.section_path == prev.section_path)):
                # 폴백하지 않는다 — 관문이 이미 보장했다
                tail = self._tail(prev.content_raw, max_chars)
                if tail:
                    c = self._prepend(c, tail, n_tokens, cpt, config)
            out.append(c)
            prev = c        # ▲ **원본이 아니라 정제된 것을 기준으로 삼는다** —
                            # 다음 청크는 이 청크의 꼬리를 봐야 하고, 꼬리는 겹침에
                            # 영향받지 않는 뒷부분이라 결과가 같다. 순서만 맞으면 된다
        return out

    # ── 내부 ────────────────────────────────────────────────────────────
    @staticmethod
    def _tail(text: str, max_chars: int) -> str:
        """뒤에서 `max_chars` 만큼, **경계에 스냅해서** 잘라 온다."""
        t = (text or "").strip()
        if not t:
            return ""
        if len(t) <= max_chars:
            return t
        cut = t[-max_chars:]
        # 앞쪽에서 첫 경계를 찾아 그 뒤부터 쓴다 — 단어·문장 중간을 안 끊는다
        m = _BOUNDARY.search(cut)
        if m:
            snapped = cut[m.end():].strip()
            if snapped:            # 스냅했더니 빈 문자열이면 스냅을 포기한다
                return snapped
        return cut.strip()

    def _prepend(self, c: Chunk, tail: str, n_tokens: int, cpt: float,
                 config: dict[str, Any]) -> Chunk:
        """꼬리를 `content` 앞에 붙이고 길이 필드를 다시 센다."""
        content = f"{tail}\n{c.content}"
        # ▲ `document_order` 는 **보존한다** — 개수가 안 바뀌므로 (D-022 ①).
        # `content_raw_hash` 도 그대로 — 원문은 안 건드렸다
        return self._rebuild(
            c,
            content=content,
            token_measure=TokenMeasure(value=estimate_tokens(content, cpt),
                                       method="estimated", estimator="chars_per_token",
                                       chars_per_token=cpt),
            char_count=len(content),
            refinement_history=self._history(
                c, config, overlap_tokens=n_tokens, overlap_chars=len(tail)),
        )
