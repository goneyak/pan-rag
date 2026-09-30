"""층 8 — **색인.** `registry` 에 `"index"` 칸만 있고 구현이 0 이던 자리다 (audit C3).

🔴 **왜 생겼나 — `[09-21 실측]`.** `./run.sh parts` §8 이 `✗ index 0 · ● retriever 2` 라고
직접 말하고 있었다: **검색기는 있는데 색인이 없다.** 그래서 러너마다 `embeddings.npy` 를
직접 열었다(5파일 22건). *"파일 형식을 아는 주체"* 가 흩어져 있던 것이다.

## 계약은 둘뿐이다 — `build` · `search`

`upsert`·`delete`·`version`·`alias`·`health`·ACL 은 **넣지 않는다.**
그건 deployment 요구사항이고, 지금 넣으면 **측정 없이 계약부터 만드는 것**이 된다.
필요가 관측되면 그때 넓힌다.

## 🔴 `excluded` 는 `build` 가 소유한다 — `search` 가 아니다

배제는 **검색의 결과가 아니라 색인을 만드는 과정에서 내려진 판단**이다.
`[09-21 실측]` 이 코퍼스에서 3,272자 표 하나가 임베더 한도(2,048)를 넘어 빠졌고,
그 문항은 **검색 실패가 아니라 원리적으로 못 맞추는 상태**였다.
그 둘을 가르려면 *"애초에 색인에 없었다"* 가 **런타임 사실**로 있어야 한다.

`indexed_ids` 를 같이 두는 이유도 같다 — 셋을 가를 수 있어야 한다.

    ① 색인엔 있었는데 검색이 못 찾았다      chunk_id ∈ indexed_ids
    ② build 단계에서 제외됐다               chunk_id ∈ excluded
    ③ 애초에 build 입력에도 없었다          둘 다 아니다

▲ **`index.was_excluded(...)` 같은 검색쪽 API 는 만들지 않는다.** 필요한 사실은
이미 `build()` 결과가 소유한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class IndexExclusion:
    """색인에 **안 들어간** 조각 하나와 그 사유.

    ▲ `reason` 을 enum 으로 올리지 않았다 — 지금 실제로 존재하는 사유가 **한 종류**뿐이라
    (`chars>N`) taxonomy 를 먼저 만들면 추정 설계가 된다. 두 번째가 나오면 그때 올린다.
    """

    chunk_id: str
    reason: str
    #: 사람이 보는 부가 정보(레인·쪽·길이·미리보기). **판정에 쓰지 않는다**
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IndexBuildResult:
    """색인을 만들며 내려진 **처분(disposition)**. 🔴 점수도 판정도 없다."""

    indexed_ids: tuple[str, ...]
    excluded: tuple[IndexExclusion, ...]

    @property
    def n_indexed(self) -> int:
        return len(self.indexed_ids)

    @property
    def excluded_ids(self) -> tuple[str, ...]:
        return tuple(e.chunk_id for e in self.excluded)

    def disposition(self, chunk_id: str) -> str:
        """🔴 **셋을 가른다** — 위 머리말의 ①②③."""
        if chunk_id in set(self.indexed_ids):
            return "indexed"
        if chunk_id in set(self.excluded_ids):
            return "excluded"
        return "not_submitted"


class IndexBase(ABC):
    """색인 어댑터. **행 순서가 계약이다** — `vector_ref` 의 `#i` 와 같아야 한다."""

    index_id: str = "base"
    version: str = "0"

    @abstractmethod
    def plan(self, chunks: Sequence, *, max_chars: int):
        """`(들어갈 것, 빠질 것)`. **임베딩 전에** 처분을 알 수 있어야 한다 —
        진입점이 그 사실을 사람에게 보여주는 자리가 임베딩 앞이다.
        `build()` 가 이것을 쓴다 — 규칙이 두 벌이 되지 않게."""

    @abstractmethod
    def build(self, chunks: Sequence, *, embed, max_chars: int) -> IndexBuildResult:
        """조각을 받아 색인을 세운다. **처분을 돌려준다.**

        `embed` 는 주입한다 — 캐시·배치·sparse 는 진입점의 관심사고
        색인이 그걸 알면 이 계약이 그 진입점 전용이 된다.
        `max_chars` 에 **기본값을 두지 않는다**: 한도는 임베더가 정하는 사실이다.
        """

    @abstractmethod
    def search(self, query_vector, top_k: int, config: dict):
        """`RetrievalResult` 를 돌려준다. **검색기와 같은 반환 계약이다.**"""

    @classmethod
    def capability(cls) -> dict[str, Any]:
        return {"available": True, "reason": None}
