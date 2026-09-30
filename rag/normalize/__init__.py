"""층 3 — 공통 형태로 합치는 자리. **정규화 규칙은 아직 없다.**

`build_elements()` 는 변환이고 규칙이 아니다. 규칙(`dedup_repeated_glyphs` 등)은
`registry.register("normalizer", ...)` 로 따로 붙는다 — 지금은 0개고,
그 사실은 `NormalizedElement.normalizations` 가 **빈 리스트**로 남긴다
("규칙을 돌렸고 해당 없었다" 와 "규칙을 안 돌렸다" 는 다르다).
"""
from rag.normalize.build import (FusionNotWired, build_document, build_elements,
                                 locator_coverage)

__all__ = ["FusionNotWired", "build_document", "build_elements", "locator_coverage"]
