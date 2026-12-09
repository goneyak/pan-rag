"""LLM 이 후보마다 관련도를 매긴다 — pointwise.

**listwise 를 안 쓰는 이유**: 후보 100개를 한 프롬프트에 넣고 순서를 받으면 모델이
id 를 빼먹거나 만들어낸다(7B 급에서 흔하다). pointwise 는 한 건씩 독립이라
**틀려도 그 한 건만 틀린다** — 실패가 국소적이다.

🔴 **느리다.** 후보 100 × 38문항 = 3,800 호출. 로컬 7B 로 한 건 1~2초면 **1~2시간**이다.
그래서 `candidate_k` 를 작게 잡고 쓰거나, 싼 리랭커로 top-20 을 만든 뒤 이것을 얹는다.
**같은 `candidate_k` 로 비교하지 않으면 리랭커 비교가 아니다** — 후보 수가 변수가 된다.

▲ **결정론이 아니다.** `temperature=0` 을 줘도 서버·양자화에 따라 흔들릴 수 있다.
`execution_class` 로 표시해야 하는 성질이고, 재현이 필요하면 점수를 artifact 로 남겨야 한다.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from rag.guards.transport import open_local
from typing import Any, Sequence

from rag import registry
from rag.rerankers.base import RerankerBase, RerankerError

PROMPT = """질문과 문서가 주어진다. 이 문서가 질문에 답할 근거를 담고 있는가?
0(무관) ~ 10(직접적인 근거) 사이 정수 하나만 출력한다. 설명하지 않는다.

질문: {q}

문서:
{d}

점수:"""


@registry.register("reranker", "llm_pointwise")
class LlmPointwiseReranker(RerankerBase):
    reranker_id = "llm_pointwise"
    version = "1"

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://localhost:11434",
                 max_chars: int = 3000, timeout: int = 120) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.max_chars = max_chars      # 프롬프트에 넣는 문서 길이 상한
        self.timeout = timeout
        self.unparsed = 0               # 숫자를 못 뽑은 건수 — 조용히 0점 처리하지 않는다

    @classmethod
    def capability(cls) -> dict[str, Any]:
        try:
            with open_local("http://localhost:11434/api/tags", timeout=3) as r:
                json.load(r)
        except Exception as exc:
            return {"available": False, "reason": f"Ollama 에 못 닿는다: {exc}"}
        return {"available": True, "reason": None}

    def _ask(self, query: str, doc: str) -> float:
        body = json.dumps({
            "model": self.model,
            "prompt": PROMPT.format(q=query, d=doc[:self.max_chars]),
            "stream": False,
            "options": {"temperature": 0, "num_predict": 8},
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with open_local(req, timeout=self.timeout) as r:
                txt = json.load(r).get("response", "")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RerankerError("Ollama transport failed") from exc

        m = re.search(r"\d+", txt)
        if not m:
            # 🔴 못 뽑았으면 센다. "전부 0점" 이 되면 리랭커가 순서를 안 바꾸고,
            # 그러면 "안 들었다" 와 "고장났다" 를 구별할 수 없다
            self.unparsed += 1
            return -1.0
        return float(min(10, int(m.group())))

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [self._ask(query, d) for d in documents]
