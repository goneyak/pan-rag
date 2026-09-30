"""층 6-b — 리랭킹. **후보를 다시 세운다. 후보를 만들지 않는다.**

무거운 의존성(torch·FlagEmbedding)은 각 어댑터가 **지연 import** 한다. 그래도
**모듈은 여기서 등록해야** 한다 — 안 그러면 `registry.available("reranker")` 가
빈 표를 내고 `--dry-run` 이 "구현 없음" 으로 오판한다.

기제가 서로 다른 것을 모은다 — **같은 기제를 두 개 붙이면 비교가 아니다.**

    bge_reranker_v2_m3   cross-encoder   질의+문서를 한 입력으로 (정확 · 느림)
    bge_m3_colbert       late interaction 토큰별 최대유사도 합 (중간)
    llm_pointwise        LLM 판정        후보마다 0~10점 (느림 · 비결정론)
"""

from rag.rerankers.base import RerankerBase, RerankerError          # noqa: F401
from rag.rerankers.flag_cross import FlagCrossReranker              # noqa: F401
from rag.rerankers.colbert import ColbertReranker                   # noqa: F401
from rag.rerankers.llm_pointwise import LlmPointwiseReranker        # noqa: F401
