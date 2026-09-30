"""`CachedEmbedder` — 임베더를 감싸 **미스만 실제로 호출한다.**

부품을 고치지 않고 **데코레이터로** 붙인다. `RerankedRetriever` 가 검색기를 감싸는 것과
같은 방식이다 — 어댑터 3종(`ollama`·`flag`·`sentence_tf`)을 하나도 안 고친다.

🔴 **순서를 보존한다.** `embed()` 의 계약은 *"(결과 메타, 벡터)가 입력과 1:1 로 대응한다"* 다.
히트와 미스를 갈라 호출한 뒤 **원래 자리로 되돌려 놓지 않으면 색인 행 순서가 깨지고,
그건 `embeddings.npy` 와 `embedding_results.jsonl` 의 대응이 어긋난다는 뜻**이다 —
조용히 틀린 벡터로 검색하게 된다.
"""
from __future__ import annotations

from typing import Any

from rag.embedders.base import EmbedderBase
from rag.embedders.cache import VectorCache
from rag.schema.chunk import Chunk
from rag.schema.embedding import EmbeddingResult


class CachedEmbedder(EmbedderBase):
    """캐시를 앞에 둔 임베더. `embedder_id` 는 **감싼 쪽 것을 그대로 쓴다** —
    artifact 메타에 `cached_ollama` 같은 이름이 남으면 `check_compatible` 이 깨진다."""

    def __init__(self, base: EmbedderBase, cache: VectorCache) -> None:
        self.base = base
        self.cache = cache
        self.embedder_id = base.embedder_id
        self.version = base.version

    @classmethod
    def capability(cls) -> Any:
        raise NotImplementedError("감싼 임베더의 capability 를 쓴다")

    def embed(self, chunks: list[Chunk], config: dict[str, Any]
              ) -> tuple[list[EmbeddingResult], list[list[float]]]:
        # 🔴 **캐시는 dense 벡터만 담는다.** sparse·ColBERT 는 형태가 달라 `VectorCache` 에
        # 안 들어간다. 그대로 히트시키면 `extra_refs` 는 메타로 복원되는데 **본체가 없다** —
        # "sparse 가 있다고 주장하는 빈 색인" 이 조용히 만들어진다.
        # **사후 점검으로 잡을 자리가 아니라 애초에 막을 자리다** (CLAUDE.md §5).
        want = {r for r in (config.get("representations") or ["dense"])}
        if want - {"dense"}:
            raise ValueError(
                f"캐시는 dense 만 담는다 — 요청 {sorted(want)}. "
                f"sparse·colbert 를 만들 때는 캐시를 끈다(`--no-cache`)")
        keys = [self._key_of(c, config) for c in chunks]
        results: list[EmbeddingResult | None] = [None] * len(chunks)
        vectors: list[list[float] | None] = [None] * len(chunks)

        miss_idx: list[int] = []
        for i, k in enumerate(keys):
            got = self.cache.get(k)
            if got is None:
                miss_idx.append(i)
                continue
            vec, meta = got
            # 🔴 캐시에 담긴 메타는 **그 청크의 것**이어야 한다. `chunk_id` 는 런마다
            # 같을 수도 다를 수도 있으므로 지금 청크 것으로 덮는다 — 벡터만 재사용한다
            meta = {**meta, "chunk_id": chunks[i].chunk_id}
            results[i] = EmbeddingResult(**meta)
            vectors[i] = vec

        if miss_idx:
            sub = [chunks[i] for i in miss_idx]
            r2, v2 = self.base.embed(sub, config)
            if len(r2) != len(sub):
                # 계약 위반 — 감싼 쪽이 일부만 돌려줬다. 조용히 넘기지 않는다
                raise RuntimeError(f"임베더가 {len(sub)}개 중 {len(r2)}개만 냈다")
            for j, i in enumerate(miss_idx):
                results[i] = r2[j]
                vectors[i] = v2[j]
                self.cache.put(keys[i], v2[j], r2[j].model_dump())

        return [r for r in results if r is not None], [v for v in vectors if v is not None]

    def embed_query(self, text: str, config: dict[str, Any]) -> list[float]:
        """질의는 캐시하지 않는다 — 매번 다르고, 캐시해도 아끼는 게 거의 없다."""
        return self.base.embed_query(text, config)

    # ── 키 ──────────────────────────────────────────────────────────────
    def _key_of(self, chunk: Chunk, config: dict[str, Any]) -> str:
        """감싼 임베더의 **계약 그대로** 키를 만든다 (D-014 ②). 여기서 새로 정의하지 않는다."""
        text = self.base._transform(self.base._source_text(chunk, config), config)
        ihash = self.base._make_input_hash(text)
        # 🔴 **`_digest` 가 어댑터마다 다르다** — ollama 는 **속성**(문자열), HF 는 **메서드**다.
        # 그대로 `getattr` 하면 HF 에서 **메서드 객체가 캐시 키에 들어간다** —
        # 키가 매 실행 달라져 캐시가 영영 안 맞거나, 더 나쁘게는 **다른 모델과 충돌**한다.
        dg = getattr(self.base, "_digest", None)
        if callable(dg):
            dg = dg()
        pr = getattr(self.base, "_precision", None)
        if callable(pr):
            pr = pr()
        return self.base._cache_key(ihash, config, dg, pr)
