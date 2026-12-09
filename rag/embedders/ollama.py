"""Ollama 어댑터. **dense 하나만 나온다** — 실측 확인(2026-09-14).

bge-m3 는 원래 dense·learned sparse·ColBERT 를 한 번에 내는데
`/api/embed` 응답에는 `embeddings` 키뿐이다. 셋을 다 쓰려면 런타임을 바꿔야 한다
(`embedding-survey.md` 제약 그래프).

**실측 사실 셋**:
- 벡터가 **이미 L2 정규화**돼 있다(norm 1.0) → **다시 정규화하지 않는다.** cosine ≡ dot
- 같은 입력 → 같은 벡터. **캐시가 성립한다**
- `prompt_eval_count` 는 **배치 전체 합계**다 → 청크별 실제 토큰 수로 쓰면 안 된다
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from rag.guards.transport import EgressDenied, open_local
from typing import Any

from rag import registry
from rag.embedders.base import EmbedderBase, EmbedderError
from rag.embedders.capability import Representation, RuntimeCapability
from rag.schema.chunk import Chunk
from rag.schema.embedding import EmbeddingResult


@registry.register("embedder", "ollama")
class OllamaEmbedder(EmbedderBase):
    embedder_id = "ollama"
    version = "1"

    @classmethod
    def capability(cls) -> RuntimeCapability:
        # 실측(2026-09-14): `/api/embed` 응답 키가 `embeddings` 뿐이다.
        # bge-m3 의 sparse·ColBERT 는 이 경로로 안 나온다
        return RuntimeCapability(
            runtime_id="ollama",
            representations=(Representation.DENSE,),
            supports_batch=True,
            supports_dimension_truncation=False,
        )

    def __init__(self, endpoint: str = "http://127.0.0.1:11434",
                 model: str = "bge-m3", timeout: float = 120.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._digest: str | None = None
        self._precision: str | None = None

    # ── 공개 ────────────────────────────────────────────────────────────
    def embed(self, chunks, config):
        batch_size = int(config.get("batch_size", 16))
        results: list[EmbeddingResult] = []
        vectors: list[list[float]] = []
        digest = self._resolve_digest()

        for start in range(0, len(chunks), batch_size):
            group = chunks[start:start + batch_size]
            texts = [self._transform(self._source_text(c, config), config) for c in group]
            vecs = self._embed_batch(group, texts)
            for c, t, v in zip(group, texts, vecs):
                ih = self._make_input_hash(t)
                results.append(EmbeddingResult(
                    chunk_id=c.chunk_id,
                    vector_ref=f"npy://embeddings.npy#{len(vectors)}",
                    input_hash=ih,
                    input_source=config.get("input_source", "content"),
                    document_prefix=config.get("document_prefix", ""),
                    embedder_id=self.embedder_id, embedder_version=self.version,
                    model_id=self._resolved_model(), model_digest=digest,
                    precision=self._precision,
                    dimension=len(v),
                    cache_key=self._cache_key(ih, config, digest, self._precision),
                    l2_norm=(_n := math.sqrt(sum(x * x for x in v))),
                    # 실측: Ollama 의 bge-m3 는 **모델이 이미 정규화한다**(norm 1.0).
                    # 재정규화하지 않고 **사실만 기록**한다
                    normalized=abs(_n - 1.0) < 1e-3,
                ))
                vectors.append(v)
        return results, vectors

    def embed_query(self, text, config):
        """질의는 `query_prefix` 를 쓴다 — 문서와 **다른 접두어**다 (D-023)."""
        payload = f"{config.get('query_prefix', '')}{text}"
        return self._call([payload])[0]

    # ── 내부 ────────────────────────────────────────────────────────────
    def _embed_batch(self, group: list[Chunk], texts: list[str]) -> list[list[float]]:
        """배치로 부르되, 실패하면 **이분 분할로 범인을 특정한다.**

        🔴 `truncate=false` 라 한도 초과가 HTTP 400 으로 오는데 **어느 청크 때문인지
        응답이 안 알려준다.** 배치를 통째로 버리거나 조용히 건너뛰면
        224개를 넣고 223개가 저장된다 — 그 사실을 아무도 모른다.
        """
        try:
            return self._call(texts)
        except EmbedderError:
            if len(group) == 1:
                raise EmbedderError(
                    f"{group[0].chunk_id}: 임베딩 실패 — 입력이 런타임 한도를 넘었거나 "
                    f"모델이 거부했다 (truncate=false 라 자르지 않는다)",
                    chunk_id=group[0].chunk_id)
            mid = len(group) // 2
            left = self._embed_batch(group[:mid], texts[:mid])
            right = self._embed_batch(group[mid:], texts[mid:])
            return left + right

    def _call(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts,
                           "truncate": False}).encode()
        req = urllib.request.Request(f"{self.endpoint}/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with open_local(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise EmbedderError(f"HTTP {e.code}") from e
        except EgressDenied:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise EmbedderError("Ollama transport failed") from e
        vecs = data.get("embeddings")
        if not vecs or len(vecs) != len(texts):
            raise EmbedderError(f"응답 개수가 안 맞는다 — 보낸 {len(texts)} · 받은 {len(vecs or [])}")
        return vecs

    def _resolved_model(self) -> str:
        return self._tag or self.model

    _tag: str | None = None

    def _resolve_digest(self) -> str | None:
        """**태그가 아니라 digest 를 캐시 키에 쓴다** — 태그는 조용히 바뀐다 (D-006)."""
        if self._digest is not None:
            return self._digest
        try:
            with open_local(f"{self.endpoint}/api/tags", timeout=10) as r:
                models = json.loads(r.read()).get("models", [])
        except EgressDenied:
            raise
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            return None
        hit = next((m for m in models if m.get("name") == self.model), None) \
            or next((m for m in models if str(m.get("name", "")).startswith(self.model)), None)
        if hit:
            self._tag = hit.get("name")
            self._digest = hit.get("digest")
            # **같은 태그라도 양자화가 다르면 다른 벡터다** — 사실로 남긴다
            self._precision = (hit.get("details") or {}).get("quantization_level")
        return self._digest
