"""정제 — 만들어진 청크의 경계·범위·중복을 조정한다 (D-020).

**청킹과 다른 단계인 이유는 캐시다.** `overlap` 을 0→64 로 바꿔도
기존 `Chunk` 를 재사용하고 여기만 다시 돈다.

정제(여기)와 보강(`chunkers/enrich.py`)은 책임이 다르다 —
**정제는 경계·범위·중복을 조정하고, 보강은 없던 맥락을 붙인다.**
"""

from rag.refiners.adjacent_merge import AdjacentMergeRefiner   # noqa: F401
from rag.refiners.base import RefinerBase          # noqa: F401
from rag.refiners.overlap import OverlapRefiner    # noqa: F401
