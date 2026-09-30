"""BM25 — **글자로 찾는다.** dense 가 원리적으로 못 가르는 자리를 겨냥한다.

왜 필요한가 — `[실측 2026-09-15]` 실패 17건 전수 진단:

    V34  질의 "25년 11월 전망에서 26년 실업률"
         top-5 가 전부 **똑같이 생긴 고용 전망표**였다.
         2026-02 · 2026-08 · 2025-08 · 2026-05 … 다른 건 각주의 날짜 문자열뿐.
         정답 2025-11 은 7위.

**뜻으로 보면 다섯 표가 같다.** `2025.11월` 과 `2026.2월` 은 임베딩 공간에서
거의 같은 벡터다. 가중치·k 로 안 풀린다 — **가르는 신호가 글자에만 있기 때문이다.**
같은 원인이 17건 중 **7건**(Q37 Q45 V03 V27 V34 V37 V40).

의존성을 새로 깔지 않는다. 순수 파이썬이고 색인은 1,898청크라 메모리에서 끝난다.

🔴 **한국어를 형태소로 자르지 않는다.** 분석기를 깔면 그것이 또 하나의 비교 축이 되고
(형태소 분석기가 달라지면 점수가 달라진다), 지금 겨냥하는 것은 **날짜·수치**다.
아래 `tokenize` 의 규약과 그 한계를 같이 읽어야 한다.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from rag.retrievers.base import RetrieverBase
from rag.schema.retrieval import RetrievalHit, RetrievalResult

# ── 토큰화 규약 ─────────────────────────────────────────────────────────────
# 숫자를 **통째로** 잡는다. `2025` 를 `20`·`02`·`25` 로 쪼개면 겨냥하는 신호가 사라진다.
# 쉼표·소수점을 품는다 — `1,700` 과 `2.9` 가 한 토큰이어야 gold anchor 값과 같은 모양이 된다.
NUM = re.compile(r"\d+(?:[.,]\d+)*")
# 한글은 **2음절 n-gram**. 조사·어미가 붙어도 겹치는 조각이 남는다.
# ▲ 한계: 형태소 경계를 모르므로 `전망의` 와 `전망을` 이 `전망` 을 공유하는 것까지가 전부다.
HANGUL = re.compile(r"[가-힣]+")
LATIN = re.compile(r"[A-Za-z]+")


def tokenize(text: str) -> list[str]:
    """숫자는 통째로 · 한글은 2-gram · 영문은 소문자 낱말.

    `[실측]` 이 코퍼스에서 가르는 신호는 `25.11`·`2,091`·`-361` 같은 것이다.
    `월`·`년` 이 붙은 형태(`25.11월`)는 숫자 토큰 `25.11` + 한글 2-gram 으로 갈린다 —
    숫자 쪽이 변별력을 갖는다.
    """
    out: list[str] = []
    for m in NUM.finditer(text):
        out.append(m.group())
    for m in HANGUL.finditer(text):
        s = m.group()
        out += [s[i:i + 2] for i in range(len(s) - 1)] if len(s) > 1 else [s]
    for m in LATIN.finditer(text):
        out.append(m.group().lower())
    return out


class BM25Retriever(RetrieverBase):
    """Okapi BM25. `query_vector` 를 **안 쓴다** — `config["query_text"]` 로 검색한다.

    ▲ 계약이 `search(query_vector, ...)` 라 인자를 받기는 한다. `representation="sparse"`
    가 그 사실을 표시한다. 벡터를 받는 건 인터페이스 호환 때문이고, **질의 임베딩이
    필요 없으므로 호출 쪽에서 계산을 건너뛸 수 있다**(실제로 hybrid 는 둘 다 쓴다).
    """

    retriever_id = "bm25"
    version = "1"
    representation = "sparse"

    def __init__(self, chunks_by_id: dict, k1: float = 1.2, b: float = 0.75) -> None:
        """`k1`·`b` 는 BM25 표준 기본값이다. **첫 판에서 튜닝하지 않는다** —
        튜닝하면 "BM25 가 듣는가" 와 "튜닝이 듣는가" 가 섞인다."""
        self.chunks = chunks_by_id
        self.k1, self.b = k1, b

        self.ids: list[str] = list(chunks_by_id)
        docs = [tokenize(chunks_by_id[i].content) for i in self.ids]
        self.lens = [len(d) for d in docs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 0.0

        # 역색인: 토큰 → [(문서번호, 빈도)]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for di, d in enumerate(docs):
            for tok, tf in Counter(d).items():
                self.postings[tok].append((di, tf))

        N = len(docs)
        # idf — 음수가 나오지 않게 +1 안에 넣는 표준형(Lucene 방식)
        self.idf = {t: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def score_all(self, query_text: str) -> dict[int, float]:
        """문서번호 → BM25 점수. **0점 문서는 안 담는다** (희소하다)."""
        scores: dict[int, float] = defaultdict(float)
        for tok in tokenize(query_text):
            p = self.postings.get(tok)
            if not p:
                continue
            idf = self.idf[tok]
            for di, tf in p:
                norm = self.k1 * (1 - self.b + self.b * self.lens[di] / (self.avg_len or 1))
                scores[di] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query_vector, top_k, config: dict[str, Any]) -> RetrievalResult:
        qt = config.get("query_text", "")
        if not qt:
            # 🔴 조용히 빈 결과를 내지 않는다 — 질의 텍스트 없이 sparse 는 성립하지 않는다
            raise ValueError("BM25 는 config['query_text'] 를 요구한다")

        scores = self.score_all(qt)
        order = sorted(scores, key=lambda d: -scores[d])[:int(top_k)]

        hits = []
        for rank, di in enumerate(order, start=1):
            cid = self.ids[di]
            c = self.chunks[cid]
            hits.append(RetrievalHit(
                rank=rank, chunk_id=cid, score=float(scores[di]),
                score_breakdown={"sparse": float(scores[di])},
                content_preview=c.content[:160], span=c.span, facets=c.facets,
            ))
        return RetrievalResult(
            query_id=config.get("query_id", "q"),
            experiment_id=config.get("experiment_id", "ad-hoc"),
            run_id=config.get("run_id"), query_text=qt, hits=hits,
            retriever_id=self.retriever_id, retriever_version=self.version,
            representation=self.representation, metric="bm25",
            stage_counts={"dense_k": None, "sparse_k": len(hits),
                          "after_fuse": None, "after_rerank": None},
            diagnostics=self._diag(config, k1=self.k1, b=self.b),
        )
