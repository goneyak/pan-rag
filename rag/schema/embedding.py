"""층 5 — `EmbeddingResult`. 청크 하나의 벡터 하나.

**`IndexedChunk` 와 다른 물건이다.** 저쪽은 *색인된 상태*이고 이건 *벡터를 만들었다* 는
사실 자체다. 색인 없이도 존재하고, 색인 저장소를 바꿔도 이건 재사용된다.

**벡터 본체는 여기 없다** — `vector_ref` 로 가리킨다. 1024차원 × 청크 수를
JSONL 에 담으면 조회 스크립트도 `grep` 도 못 쓴다(CLAUDE.md 규칙 10).
"""

from __future__ import annotations

import hashlib

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


def input_hash(text: str) -> str:
    """**실제로 모델에 보낸 문자열**의 해시. 캐시 키의 기준이다 (D-023).

    `Chunk.content_raw_hash` 와 다르다 — 이건 prefix 가 붙은 뒤의 최종 입력이다.
    """
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


class EmbeddingResult(StrictModel):
    """청크 하나 → 벡터 하나. **무엇으로 어떻게 만들었는지가 다 들어 있다.**"""

    chunk_id: str
    vector_ref: str                       # "npy://embeddings.npy#42" — 본체는 안 담는다

    # ── dense 외의 표현 ──────────────────────────────────────────────────
    extra_refs: dict[str, str] = Field(default_factory=dict)
    # 🔴 **표현마다 저장 형태가 달라 한 npy 에 못 담는다.**
    #   dense    (N, dim) float32 행렬          → `vector_ref`
    #   sparse   {token_id: weight} 청크마다     → 여기. "jsonl://sparse_weights.jsonl#42"
    #   colbert  (n_tokens, dim) 청크마다        → 여기 (아직 안 만든다)
    # **기본값이 빈 dict 인 이유** — dense 만 있는 기존 artifact 가 그대로 읽혀야 한다.
    # 없음(`{}`)과 "sparse 를 만들었다" 를 가르는 것이 이 필드의 일이다.
    # ▲ `vector_ref` 와 **같은 행 번호**를 쓴다. 어긋나면 엉뚱한 sparse 로 점수를 낸다

    # ── 무엇을 넣었나 ────────────────────────────────────────────────────
    input_hash: str
    # 🔴 **모델에 실제로 보낸 문자열**의 해시(prefix 포함). 캐시 키의 기준.
    # `content_raw_hash` 가 아니다 — 같은 청크라도 prefix·input_source 가 다르면 다른 벡터다
    input_source: str = "content"         # content | content_raw | summary | ...
    document_prefix: str = ""             # 🔴 빈 값도 **명시적으로 남긴다** (D-023)

    # ── 무엇으로 만들었나 ────────────────────────────────────────────────
    embedder_id: str                      # "ollama"
    embedder_version: str = "1"           # **로직을 고치면 올린다**
    model_id: str                         # ★ 해결된 태그 — `bge-m3:latest` (D-006)
    model_digest: str | None = None
    # 태그가 조용히 바뀌어도 digest 는 안 바뀐다 (D-006).
    # 🔴 **None = "모른다"** 다. 없으면 호환성 판정이 약해지고 캐시가 양자화 변경을 못 잡는다
    precision: str | None = None
    # "F16" · "Q8_0" · "float32" — 🔴 **같은 모델명이라도 정밀도가 다르면 다른 벡터다.**
    # Ollama 의 qwen3-embedding:0.6b(639MB, Q8급)와 Databricks 원본판이 그 예다.
    # 모델 카드도 경고한다 — *low-bit cosine drift cascades through vector similarity*
    dimension: int = Field(ge=1)

    # ── 캐시 ─────────────────────────────────────────────────────────────
    cache_key: str
    # hash(input_hash + embedder_id + version + resolved_config + model_digest) — D-014 ②.
    # 🔴 **`run_id`·`chunker_config`·`document_order`·`content_raw_hash` 는 안 들어간다** —
    # 그것들이 달라도 같은 문자열을 같은 모델에 넣으면 같은 벡터다

    # ── 관측값 ───────────────────────────────────────────────────────────
    actual_input_tokens: int | None = None
    # **실제 모델 토크나이저 기준.** `Chunk.token_measure`(청킹 시점 추정)와 **다른 값이다**
    # (D-022 ②). 배치로 부르면 합계만 와서 청크별로는 못 얻는다 → None
    l2_norm: float | None = None          # 검증용 기록. **다시 정규화하지 않는다**
    normalized: bool | None = None
    # 🔴 **"dense 는 항상 정규화" 를 전역 가정하면 안 된다.** Ollama 의 bge-m3 는
    # 모델이 해주지만(실측 norm 1.0) SentenceTransformers 는 **설정**이다.
    # 검색이 `dot` 을 써도 되는지가 여기서 갈린다 — None = 모른다

    @model_validator(mode="after")
    def _norm_is_sane(self) -> EmbeddingResult:
        # 0 벡터는 임베딩 실패의 전형적 증상인데 HTTP 200 으로 온다
        if self.l2_norm is not None and self.l2_norm <= 0:
            raise ValueError(f"{self.chunk_id}: l2_norm={self.l2_norm} — 0 벡터다")
        return self
