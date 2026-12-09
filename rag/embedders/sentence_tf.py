"""SentenceTransformers 어댑터 — **로컬에서 HF 모델을 직접 돌린다.**

**왜 필요한가** — Ollama 에 없는 모델이 많다. KURE-v1 · KoE5 · BGE-m3-ko ·
gte-multilingual-base 는 전부 HF 에만 있다(`embedding-models.md` 8절).

🔴 **torch 가 필요하다(수 GB).** 그래서 **모듈 최상단에서 import 하지 않는다** —
그러면 torch 없는 환경에서 `rag.embedders` 패키지 전체가 죽고 **Ollama 어댑터까지
못 쓰게 된다.** 지연 import 하고, 없으면 `capability()` 가 사유를 돌려준다.

**Ollama 와 갈리는 점**:
- 정규화를 **우리가 해야 한다** — Ollama 는 모델이 해줬지만 여기는 설정이다
- 실제 토큰 수를 **청크별로 얻을 수 있다**(토크나이저에 직접 묻는다)
- Matryoshka 모델이면 **차원을 잘라 쓸 수 있다** (학습된 모델에서만 합법)
"""

from __future__ import annotations

from typing import Any

from rag import registry
from rag.guards.transport import cached_model_path
from rag.embedders.base import EmbedderBase, EmbedderError
from rag.embedders.capability import Representation, RuntimeCapability
from rag.schema.embedding import EmbeddingResult


@registry.register("embedder", "sentence_transformers")
class SentenceTransformersEmbedder(EmbedderBase):
    embedder_id = "sentence_transformers"
    version = "1"

    @classmethod
    def capability(cls) -> RuntimeCapability:
        """**의존성 유무를 여기서 알린다** — dry-run 이 실행 전에 보게."""
        try:
            import sentence_transformers  # noqa: F401
            reason = None
        except ImportError as e:
            reason = (f"sentence-transformers 미설치 — `uv run --with sentence-transformers` "
                      f"({e})")
        return RuntimeCapability(
            runtime_id="sentence_transformers",
            representations=(Representation.DENSE,),
            supports_batch=True,
            # Matryoshka 학습 모델에서만 합법이다 — 모델 정책이 따로 판정한다
            supports_dimension_truncation=True,
            unavailable_reason=reason,
        )

    def __init__(self, model: str = "BAAI/bge-m3", device: str | None = None,
                 trust_remote_code: bool = False) -> None:
        self.model_name = model
        self.device = device
        if trust_remote_code:
            raise ValueError("remote model code is not permitted")
        self.trust_remote_code = False
        self._model = None

    # ── 공개 ────────────────────────────────────────────────────────────
    def embed(self, chunks, config):
        m = self._load()
        normalize = config.get("normalization", "model_native") != "none"
        batch_size = int(config.get("batch_size", 16))
        dim_cut = config.get("dimension")

        texts = [self._transform(self._source_text(c, config), config) for c in chunks]
        self._check_limits(m, chunks, texts, config)

        vecs = m.encode(texts, batch_size=batch_size, normalize_embeddings=normalize,
                        convert_to_numpy=True, show_progress_bar=False)
        results: list[EmbeddingResult] = []
        out_vecs: list[list[float]] = []
        for i, (c, t) in enumerate(zip(chunks, texts)):
            v = vecs[i]
            if dim_cut:
                v = self._truncate(v, int(dim_cut), normalize)
            ih = self._make_input_hash(t)
            results.append(EmbeddingResult(
                chunk_id=c.chunk_id,
                vector_ref=f"npy://embeddings.npy#{i}",
                input_hash=ih,
                input_source=config.get("input_source", "content"),
                document_prefix=config.get("document_prefix", ""),
                embedder_id=self.embedder_id, embedder_version=self.version,
                model_id=self.model_name, model_digest=self._digest(),
                precision=self._precision(),
                dimension=len(v),
                cache_key=self._cache_key(ih, config, self._digest(), self._precision()),
                # **청크별 실제 토큰 수를 얻을 수 있다** — Ollama 배치와 다른 점
                actual_input_tokens=len(m.tokenizer.encode(t)),
                l2_norm=float((v ** 2).sum() ** 0.5),
                normalized=normalize,   # **여기서는 설정이다** — 모델이 해주는 게 아니다
            ))
            out_vecs.append([float(x) for x in v])
        return results, out_vecs

    def embed_query(self, text, config):
        m = self._load()
        normalize = config.get("normalization", "model_native") != "none"
        payload = f"{config.get('query_prefix', '')}{text}"
        v = m.encode([payload], normalize_embeddings=normalize, convert_to_numpy=True)[0]
        if config.get("dimension"):
            v = self._truncate(v, int(config["dimension"]), normalize)
        return [float(x) for x in v]

    # ── 내부 ────────────────────────────────────────────────────────────
    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbedderError(
                f"sentence-transformers 가 없다 — `uv run --with sentence-transformers`. ({e})"
            ) from e
        self._model = SentenceTransformer(cached_model_path(self.model_name), device=self.device,
                                          trust_remote_code=False, local_files_only=True)
        return self._model

    def _check_limits(self, m, chunks, texts, config) -> None:
        """🔴 **조용히 자르지 않는다.** SentenceTransformers 는 기본이 truncate 다 —
        Ollama 의 `truncate=false` 에 해당하는 게 없어서 **우리가 막아야 한다**(D-021).
        """
        if config.get("allow_truncation", False):
            return
        limit = getattr(m, "max_seq_length", None)
        if not limit:
            return
        for c, t in zip(chunks, texts):
            n = len(m.tokenizer.encode(t))
            if n > limit:
                raise EmbedderError(
                    f"{c.chunk_id}: 실제 {n} 토큰 > 모델 한도 {limit} — "
                    f"**자르지 않고 FAIL 한다**(D-021). 청크를 줄이거나 "
                    f"allow_truncation 을 의식적으로 켠다", chunk_id=c.chunk_id)

    @staticmethod
    def _truncate(v, dim: int, normalize: bool):
        """Matryoshka 절단. ▲ **학습된 모델에서만 합법이다** — 아무 모델이나 자르면
        성능 손실이 얼마인지 모른다. 모델 정책(`matryoshka_dims`)이 판정한다."""
        v = v[:dim]
        if normalize:
            n = (v ** 2).sum() ** 0.5
            if n > 0:
                v = v / n
        return v

    def _digest(self) -> str | None:
        """HF 모델은 태그 대신 **commit hash** 가 지문이다.

        🔴 **None 을 그냥 두면 호환성 관문이 조용히 통과시킨다** — 실제로 얻을 수 있으니
        얻는다(실측: `1110a243…`).
        """
        m = self._model
        if m is None:
            return None
        am = getattr(m._first_module(), "auto_model", None)
        h = getattr(getattr(am, "config", None), "_commit_hash", None)
        if h:
            return h
        card = getattr(m, "model_card_data", None)
        return getattr(card, "base_model_revision", None)

    def _precision(self) -> str | None:
        """가중치 dtype. **같은 모델이라도 정밀도가 다르면 다른 벡터다.**"""
        m = self._model
        if m is None:
            return None
        am = getattr(m._first_module(), "auto_model", None)
        try:
            return str(next(am.parameters()).dtype).replace("torch.", "")
        except Exception:
            return None
