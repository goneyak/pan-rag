"""bge-reranker-v2-m3 (cross-encoder) 어댑터.

🔴 **torch + FlagEmbedding 이 필요하다.** 최상단에서 import 하지 않는다 —
`rag.rerankers` 를 부르는 것만으로 torch 를 끌어오면, 리랭커를 안 쓰는 경로가
같이 무거워지고 없는 환경에서는 통째로 못 쓰게 된다 (`embedders` 의 같은 함정).

**왜 cross-encoder 인가** — dense/sparse 는 질의와 문서를 **따로** 벡터로 만든 뒤 비교한다.
cross-encoder 는 둘을 **한 입력으로 붙여서** 읽으므로 "이 표의 각주 날짜가 질의의 시점과
같은가" 같은 판단을 할 수 있다. `[실측]` 이 코퍼스에서 필요한 것이 정확히 그것이다.

부수 효과로 **sparse 의 표 강등을 받지 않는다** — BM25 는 어휘 겹침을 세므로
어휘가 적은 표가 구조적으로 밀린다(실측: bm25 단독 `table 0/6`).
"""
from __future__ import annotations

from typing import Any, Sequence

from rag import registry
from rag.guards.transport import cached_model_path
from rag.rerankers.base import RerankerBase, RerankerError


def _root_cause(exc: BaseException) -> str:
    """예외 사슬을 끝까지 따라가 **가장 안쪽 원인**을 한 줄로.

    `ImportError` 가 `AttributeError` 를 감싸고 그것이 다시 `ModuleNotFoundError` 로
    번역되는 식이라, 바깥만 보면 *"모듈이 없다"* 로 읽힌다 — 원인은 안쪽에 있다.
    """
    seen, cur = set(), exc
    while True:
        nxt = cur.__cause__ or cur.__context__
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(cur)); cur = nxt
    inner = f"{type(cur).__name__}: {cur}"
    outer = f"{type(exc).__name__}: {exc}"
    return inner if inner == outer else f"{outer}  ← {inner}"


@registry.register("reranker", "bge_reranker_v2_m3")
class FlagCrossReranker(RerankerBase):
    reranker_id = "bge_reranker_v2_m3"
    version = "1"

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3",
                 use_fp16: bool = True, batch_size: int = 16,
                 max_length: int = 2048) -> None:
        """`max_length` 를 **명시한다.** 기본값에 맡기면 조용히 잘린다.

        🔴 `[실측]` 이 코퍼스에는 **32,792자 청크**가 있다(`BlockChunker` 가 단일 요소를
        못 쪼개는 경우 · HANDOFF 함정). 모델 한도는 8192 토큰이고, 한도를 넘는 입력은
        **뒤가 버려진다** — 표의 앞 몇 행만 보고 판단하게 된다.

        2048 을 고른 이유: 임베딩 단계의 한도가 2,048 토큰이고(D-027 로 그 초과분 13건은
        색인에서 제외했다), **같은 한도를 쓰면 리랭커가 임베딩이 못 본 것을 보지 않는다** —
        두 층이 다른 것을 보면 왜 순위가 바뀌었는지 해석할 수 없다.
        ▲ 한도를 올리는 것은 별도 축이다. 올릴 때는 그것만 바꿔서 비교한다.
        """
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self.truncated = 0            # 몇 건이 잘렸나 — 조용히 넘기지 않는다
        self._model = None            # 지연 로딩 — 첫 호출에서 올린다

    @classmethod
    def capability(cls) -> dict[str, Any]:
        """쓸 수 있나. **못 쓰면 왜 못 쓰는지 원인을 보존한다.**

        🔴 `[09-21 실측]` 전에는 어떤 실패든 *"의존성 없음"* 으로 뭉갰다. 실제 원인은
        `AttributeError: module 'profile' has no attribute 'run'` — **의존성은 다 있었고**
        `runners/profile.py` 가 표준 `profile` 을 가린 것이었다. 그 번역이 원인을 지워
        **이틀을 "환경 문제" 로 헤맸다.** 진단 계층이 정보를 파괴하면 진단이 아니다.

        ▲ traceback 전체는 싣지 않는다 — 사람이 원인을 **식별**할 최소 정보면 된다.
        """
        try:
            import FlagEmbedding  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:          # ImportError 만이 아니다 — 위가 그 실증이다
            return {"available": False, "reason": _root_cause(exc)}
        return {"available": True, "reason": None}

    def _load(self):
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
            except ImportError as exc:
                raise RerankerError(
                    f"FlagEmbedding 이 없다 — `uv sync --extra ml` 로 깐다: {exc}")
            # `use_fp16` 은 속도용이다. **점수의 절대값이 조금 달라진다** —
            # 순위만 쓰므로 무해하지만, 점수를 임계값으로 쓰게 되면 그때 다시 본다
            # ▲ FlagReranker 는 진행바를 끄는 인자가 **없다**(실측: `silent` 미지원).
            # tqdm 은 stderr 로 가므로 **호출 쪽에서 `2>&1` 을 쓰지 않으면** 리포트가 안 덮인다.
            # 코드로 억지로 막지 않는다 — 막으면 진짜 에러도 같이 사라진다
            self._model = FlagReranker(cached_model_path(self.model_name), use_fp16=self.use_fp16)
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        m = self._load()
        # 대략 한 토큰 ≈ 한국어 1.5자. 정확한 세기는 토크나이저가 하지만, **잘렸는지 여부를
        # 세려면 여기서 재야 한다** — compute_score 는 잘랐다고 알려주지 않는다
        limit_chars = self.max_length * 2
        self.truncated += sum(1 for d in documents if len(d) > limit_chars)
        pairs = [[query, d] for d in documents]
        out = m.compute_score(pairs, batch_size=self.batch_size,
                              max_length=self.max_length, normalize=False)
        # 한 쌍이면 스칼라를 돌려준다 — 길이 계약을 깨지 않게 감싼다
        return [float(out)] if isinstance(out, (int, float)) else [float(x) for x in out]
