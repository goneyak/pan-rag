"""임베딩 부품의 계약.

**청크를 받아 벡터를 돌려준다. 그게 전부다** — 색인·검색은 모른다.

`ChunkerBase`·`RefinerBase` 와 같은 모양을 쓴다 — `id` · `version` · `execution_class`.
비대칭이 생기면 캐시 키 논리가 한쪽만 빠진다 (D-022 ③ 에서 실제로 그랬다).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from rag.chunkers.base import ExecutionClass
from rag.embedders.capability import Representation, RuntimeCapability
from rag.schema.chunk import Chunk, config_hash
from rag.schema.embedding import EmbeddingResult, input_hash


class EmbedderError(RuntimeError):
    """임베딩이 실패했다. **조용히 건너뛰지 않는다** — 223개를 저장하면 안 된다."""

    def __init__(self, message: str, chunk_id: str | None = None) -> None:
        super().__init__(message)
        self.chunk_id = chunk_id


class EmbedderBase(ABC):
    """임베딩 부품 하나. `registry.register("embedder", <이름>)` 로 등록한다."""

    embedder_id: str
    version: str = "1"
    execution_class: ExecutionClass = ExecutionClass.EMBEDDING

    @classmethod
    @abstractmethod
    def capability(cls) -> RuntimeCapability:
        """이 런타임이 **무엇을 낼 수 있나.** dry-run 이 이걸 보고 불가능 조합을 막는다.

        모델이 아니라 **런타임**이 정한다 — bge-m3 는 셋을 다 내는 모델인데
        Ollama 경로로는 dense 만 나온다(실측).
        """

    #: 🔴 캐시 키에 들어가는 설정만. 나머지는 **입력이거나 provenance 다** (D-023)
    CONFIG_KEYS = ("input_source", "document_prefix", "dimension", "normalization")

    @abstractmethod
    def embed(self, chunks: list[Chunk], config: dict[str, Any]
              ) -> tuple[list[EmbeddingResult], list[list[float]]]:
        """청크 목록 → (결과 메타, 벡터 본체). **순서가 1:1 로 대응한다.**

        실패하면 `EmbedderError` 를 던진다 — **일부만 돌려주지 않는다.**
        224개를 넣었는데 223개가 나오면 그 사실을 아무도 모른 채 색인이 된다.
        """

    @abstractmethod
    def embed_query(self, text: str, config: dict[str, Any]) -> list[float]:
        """질의 하나 → 벡터.

        **문서와 다른 경로인 이유** — `query_prefix` 가 따로 있다. E5 계열은
        질의에만 `"query: "` 를 붙여야 하고, 한쪽만 붙이면 검색이 조용히 나빠진다 (D-023).
        """

    # ── 하위 구현이 같이 쓰는 것 ────────────────────────────────────────
    def _transform(self, text: str, config: dict[str, Any]) -> str:
        """모델에 **실제로 보낼 문자열**을 만든다. 캐시 키가 이것의 해시다."""
        return f"{config.get('document_prefix', '')}{text}"

    def _source_text(self, chunk: Chunk, config: dict[str, Any]) -> str:
        """무엇을 벡터로 만드나 (D-023 ②). **같은 청크라도 이게 다르면 다른 벡터다.**"""
        src = config.get("input_source", "content")
        if src == "content":
            return chunk.content
        if src == "content_raw":
            # `content_raw` 가 없으면 폴백하지 않는다 — 폴백은 조용한 오류의 통로다
            if chunk.content_raw is None:
                raise EmbedderError(
                    f"input_source=content_raw 인데 content_raw 가 없다", chunk.chunk_id)
            return chunk.content_raw
        raise EmbedderError(f"모르는 input_source: {src}")

    def _cache_key(self, ihash: str, config: dict[str, Any], model_digest: str | None,
                   precision: str | None = None) -> str:
        """`hash(입력 + 부품 + 버전 + 해결된 설정 + 모델 digest)` — D-014 ②.

        🔴 **`run_id`·`chunker_config`·`document_order`·`content_raw_hash` 는 안 들어간다.**
        그것들이 달라도 **같은 문자열을 같은 모델에 넣으면 같은 벡터**다.
        """
        resolved = {k: config.get(k) for k in self.CONFIG_KEYS if k in config}
        return config_hash({
            "input_hash": ihash,
            "embedder_id": self.embedder_id,
            "embedder_version": self.version,
            "config": resolved,
            "model_digest": model_digest,
            # 🔴 **digest 가 없어도 정밀도는 키에 넣는다** — 양자화를 바꾸면 벡터가 달라지는데
            # 캐시가 못 잡으면 **옛 벡터를 새 설정 결과로 쓴다**
            "precision": precision,
        })

    @staticmethod
    def _make_input_hash(text: str) -> str:
        return input_hash(text)
