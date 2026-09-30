"""층 8 — 생성. **근거를 받아 답을 만든다. 근거를 찾지는 않는다.**

검색과 가르는 이유는 실측에 있다 — study-rag v2 로그:

    판본을 비교해 최신을 골랐다. **생성층이 검색층을 보정한 것**

즉 **검색이 틀려도 생성이 맞출 수 있고, 검색이 맞아도 생성이 틀릴 수 있다.**
지금까지 잰 `통과 30/38` 은 *"근거를 top-5 에 넣었나"* 일 뿐 *"답이 맞았나"* 가 아니다.
두 층을 갈라 재야 어느 쪽을 고쳐야 하는지 알 수 있다.

🔴 **생성기와 채점기(judge)를 같은 모델로 쓰지 않는다.** 자기가 쓴 답을 자기가 채점하면
점수가 부풀려진다. 이 계약은 그것을 강제하지 않지만(런타임 선택이다) **런 기록에
두 모델을 다 남겨서** 나중에 같은지 확인할 수 있게 한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from rag.schema.chunk import Span
from rag.schema.document import StrictModel


class ContextChunk(StrictModel):
    """생성에 넣는 근거 한 조각. **출처를 같이 넣는다** — 안 넣으면 인용을 못 한다."""

    rank: int
    chunk_id: str
    content: str
    edition: str | None = None
    # ▲ `page_start` 칸은 **지웠다** (P-064 · 3d). unit 을 모르는 정수라 "p.3" 인지 "slide 3" 인지
    # 못 갈랐다. 위치는 아래 `span` 하나이고, 표시는 `context/citation.py` 가 한다
    lane: str | None = None
    # 청크의 원문 범위(unit 포함). **None 이 정상인 경우가 있다** — 본문을 못 찾아
    # preview 로 떨어진 근거는 범위를 모른다. 모르는 범위를 지어내지 않는다(P-064 ②)
    span: Span | None = None


class AnswerResult(StrictModel):
    """생성 한 번의 결과. **무엇을 보고 답했는지**가 답만큼 중요하다."""

    case_id: str
    query: str
    answer: str
    # 🔴 **넣은 근거를 그대로 남긴다.** 나중에 "검색이 나빴나 생성이 나빴나" 를
    # 가르려면 그 시점에 무엇이 들어갔는지를 알아야 한다
    context_ids: list[str] = []
    context_chars: int = 0
    n_context: int = 0
    generator_id: str = ""
    model: str = ""
    # 🔴 **어느 프롬프트 판본으로 낸 답인가.** 런 파일만 보고 알 수 있어야 한다 (D-045)
    prompt_id: str = ""
    # 답을 못 만들었다고 스스로 말했나 — 기권 능력(`no_answer`·`false_premise`)의 재료
    abstained: bool = False
    error: str | None = None
    raw_meta: dict[str, Any] = {}


class GeneratorBase(ABC):
    generator_id: str
    version: str = "1"

    @abstractmethod
    def generate(self, query: str, contexts: "Any") -> AnswerResult:
        """근거로 답한다. **근거 밖 지식을 쓰지 않는다**는 것이 프롬프트의 계약이다.

        🔴 **`contexts` 는 `rag.context.ContextPackage` 다** `[09-21 · 층 10 분리]`.
        후보 선택·버림·자름·예산은 **층 10 이 이미 끝냈다** — 생성기는 받은 것을
        프롬프트에 넣고 부를 뿐이다.
        ▲ `Sequence[ContextChunk]` 도 받는다(하위호환). 그때는 어댑터가 기본 예산으로
        **스스로 조립하고**, 층 10 을 안 태웠다는 사실을 `raw_meta` 에 남긴다.
        """

    @classmethod
    def capability(cls) -> dict[str, Any]:
        return {"available": True, "reason": None}
