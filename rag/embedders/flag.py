"""FlagEmbedding 어댑터 — **bge-m3 의 3중 표현을 여는 유일한 길.**

```
bge-m3 ─ Ollama         → dense                       ← 지금
bge-m3 ─ FlagEmbedding  → dense + sparse + ColBERT
```

**같은 모델인데 같은 실험이 아니다**(`embedding-survey.md` 제약 그래프).
sparse 를 얻으면 BM25 없이도 hybrid 가 되고, ColBERT 를 얻으면 late interaction 이 열린다.

🔴 **표현마다 저장 형태가 다르다** — dense 만 `(N, dim)` 행렬이고,
sparse 는 `{token_id: weight}` 이고, ColBERT 는 청크마다 `(n_tokens, dim)` 이다.
**한 npy 에 못 담는다.** 그래서 `EmbeddingResult.vector_ref` 외에
`extra_refs` 로 가리킨다 — sparse 는 `jsonl://sparse_weights.jsonl#<행>`.

🔴 **sparse 본체는 `EmbeddingResult` 에 안 담는다.** `{token_id: weight}` 를 행마다
넣으면 artifact 를 `grep` 으로 못 본다(CLAUDE.md 규칙 10). 마지막 실행분을
`last_sparse` 로 들고 있고 **꺼내는 것은 배선의 일**이다 (D-051).
▲ 그래서 **`CachedEmbedder` 로 감싸면 sparse 를 잃는다** — 캐시는 dense 만 담는다.
조용히 잃지 않도록 `CachedEmbedder` 가 sparse 요청을 **거부**한다.

▲ **torch + FlagEmbedding 이 필요하다(수 GB).** 지연 import 한다 — 없으면
`capability()` 가 사유를 돌려주고 **다른 어댑터는 멀쩡히 돈다.**
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.guards.transport import cached_model_path
from rag.embedders.base import EmbedderBase, EmbedderError
from rag.embedders.capability import Representation, RuntimeCapability
from rag.schema.embedding import EmbeddingResult


@registry.register("embedder", "flag")
class FlagEmbedder(EmbedderBase):
    embedder_id = "flag"
    version = "1"

    @classmethod
    def capability(cls) -> RuntimeCapability:
        try:
            import FlagEmbedding  # noqa: F401
            reason = None
        except ImportError as e:
            reason = f"FlagEmbedding 미설치 — `uv sync --extra ml` ({e})"
        return RuntimeCapability(
            runtime_id="flag",
            # 🔴 **셋을 다 낸다** — 이게 이 어댑터의 존재 이유다
            representations=(Representation.DENSE, Representation.SPARSE,
                             Representation.COLBERT),
            supports_batch=True,
            supports_dimension_truncation=False,
            unavailable_reason=reason,
        )

    def __init__(self, model: str = "BAAI/bge-m3", use_fp16: bool = True) -> None:
        self.model_name = model
        self.use_fp16 = use_fp16
        self._model = None
        #: 마지막 실행의 sparse·ColBERT. **dense 와 형태가 달라 따로 든다**
        self.last_sparse: list[dict] = []
        self.last_colbert: list[Any] = []
        #: 마지막 `embed_query` 의 sparse. None = 안 만들었다
        self.last_query_sparse: dict | None = None

    def embed(self, chunks, config):
        m = self._load()
        want = {r for r in (config.get("representations") or ["dense"])}
        texts = [self._transform(self._source_text(c, config), config) for c in chunks]

        out = m.encode(
            texts,
            batch_size=int(config.get("batch_size", 16)),
            max_length=int(config.get("max_length", 8192)),
            return_dense="dense" in want,
            return_sparse="sparse" in want,
            return_colbert_vecs="colbert" in want,
        )
        dense = out.get("dense_vecs")
        if dense is None:
            raise EmbedderError("dense 를 안 요청했다 — 지금 계약은 dense 를 전제한다")
        self.last_sparse = list(out.get("lexical_weights") or [])
        self.last_colbert = list(out.get("colbert_vecs") or [])

        # 🔴 **요청했는데 안 왔으면 터뜨린다.** 빈 `last_sparse` 를 그대로 두면
        # `extra_refs` 가 안 붙고, 뒤에서 "sparse 가 없는 색인" 이 조용히 만들어진다
        if "sparse" in want and len(self.last_sparse) != len(chunks):
            raise EmbedderError(
                f"sparse 를 요청했는데 {len(chunks)}개 중 {len(self.last_sparse)}개만 왔다")

        results, vecs = [], []
        for i, (c, t) in enumerate(zip(chunks, texts)):
            v = dense[i]
            ih = self._make_input_hash(t)
            norm = float((v ** 2).sum() ** 0.5)
            # ▲ **행 번호는 `vector_ref` 와 같다.** 저장 시점에 `embed_run` 이 둘 다 다시 쓴다
            extra = ({"sparse": f"jsonl://sparse_weights.jsonl#{i}"}
                     if "sparse" in want else {})
            results.append(EmbeddingResult(
                chunk_id=c.chunk_id,
                vector_ref=f"npy://embeddings.npy#{i}",
                extra_refs=extra,
                input_hash=ih,
                input_source=config.get("input_source", "content"),
                document_prefix=config.get("document_prefix", ""),
                embedder_id=self.embedder_id, embedder_version=self.version,
                model_id=self.model_name, model_digest=self._digest(),
                precision="float16" if self.use_fp16 else "float32",
                dimension=len(v),
                cache_key=self._cache_key(ih, config, self._digest(), "float16" if self.use_fp16 else "float32"),
                actual_input_tokens=None,   # FlagEmbedding 은 청크별 토큰 수를 안 준다
                l2_norm=norm,
                normalized=abs(norm - 1.0) < 1e-3,
            ))
            vecs.append([float(x) for x in v])
        return results, vecs

    def embed_query(self, text, config):
        """질의 → dense 벡터. **sparse 는 반환값이 아니라 `last_query_sparse` 로 낸다.**

        🔴 **계약(`-> list[float]`)을 넓히지 않는 이유** — `embed_query` 는 어댑터 4종이
        구현하고 호출 쪽이 여럿이다. 반환 타입을 바꾸면 sparse 를 안 쓰는 경로까지 다 고쳐야
        한다. `embed()` 가 `last_sparse` 로 내는 것과 **같은 패턴**을 쓴다.
        꺼내는 것은 배선의 일이다 (D-051).

        ▲ `config["representations"]` 에 `sparse` 가 없으면 **만들지 않는다** —
        sparse 계산은 공짜가 아니고, 안 쓸 것을 만들면 dense 전용 런이 느려진다.
        """
        m = self._load()
        payload = f"{config.get('query_prefix', '')}{text}"
        want = {r for r in (config.get("representations") or ["dense"])}
        out = m.encode([payload], return_dense=True, return_sparse="sparse" in want,
                       return_colbert_vecs=False)
        lw = list(out.get("lexical_weights") or [])
        #: 마지막 질의의 sparse. **없으면 None** — 빈 dict 와 가른다
        # (빈 dict 는 "만들었는데 매칭 토큰이 0" 이고 None 은 "안 만들었다")
        self.last_query_sparse = lw[0] if lw else None
        return [float(x) for x in out["dense_vecs"][0]]

    def _digest(self) -> str | None:
        """FlagEmbedding 내부의 HF 모델에서 commit hash 를 꺼낸다.

        **None 을 그대로 두면 호환성 관문이 조용히 통과시킨다** — 그건 구멍이다.
        """
        m = self._model
        if m is None:
            return None
        for attr in ("model", "_model"):
            inner = getattr(m, attr, None)
            cfg = getattr(getattr(inner, "model", inner), "config", None)
            h = getattr(cfg, "_commit_hash", None)
            if h:
                return h
        return None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as e:
            raise EmbedderError(
                f"FlagEmbedding 이 없다 — `uv sync --extra ml`. ({e})") from e
        self._model = BGEM3FlagModel(cached_model_path(self.model_name), use_fp16=self.use_fp16)
        return self._model
