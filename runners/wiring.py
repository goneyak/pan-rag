"""배선 정본 — **스펙 하나를 받아 검색기를 조립한다.**

🔴 **왜 이 파일이 생겼나.** 같은 조립 코드가 `eval_run`·`answer_run`·`fail_diag`·
`pipe_check` **네 벌**로 복사돼 있었다. 단계를 하나 넣으려면 네 곳을 고쳐야 했고,
실제로 `answer_run` 은 분해 축을 받지만 `fail_diag` 는 안 받는 식으로 이미 갈라져 있었다.
갈라지면 *"검색이 나빴나 생성이 나빴나"* 를 못 가른다.

## 순서는 여기서 정하지 않는다

순서 규약의 정본은 `PipelineSpec.stage_order()` 다 (D-033). 이 파일은 **그 순서대로 감싸기만**
한다. 둘이 어긋나면 `assert_wiring_matches_spec()` 이 터진다 — 주석으로 맞춰두는 것과
코드가 대조하는 것은 다르다.

## 🔴 `post:` 단계는 전부 검색기 데코레이터다

`stage_order()` 는 soft필터·dedup·분해·MMR 을 `post:` 로 부르지만, 구현은 전부
**데코레이터**라 검색기 체인 안에서 돈다. `QueryPipeline` 은 이들을 따로 돌리지 않는다 —
**여기서 감싸주지 않으면 조용히 안 걸린다.** 흔적(span)에도 retriever 하나로 뭉쳐 찍힌다.

`[리뷰 지적 2026-09-15]` 전에는 **dedup 만 `QueryPipeline.run()` 안에 있어서
선언(`…→dedup→분해→MMR`)과 실행(`…→분해→MMR→dedup`)이 어긋나 있었다.**
`DedupedRetriever` 로 올려 체인에 넣었고, 아래 `assert_wiring_matches_spec()` 이 대조한다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from _boot import ROOT                                            # noqa: F401,E402

from rag.indexes.population import indexed_chunks, lexical_chunks, POPULATION_POLICY, LEXICAL_POPULATION
from rag.pipeline import PipelineSpec                                   # noqa: E402
from rag.retrievers import (BM25Retriever, DecomposedRetriever,         # noqa: E402
                            DedupedRetriever, DenseExactRetriever,
                            FilteredRetriever, HybridRRFRetriever,
                            LaneFilteredRetriever,
                            SparseVectorRetriever,
                            MMRRetriever, RerankedRetriever,
                            CompatibilityGuard)

# 🔴 **`CONFIG` 리터럴을 지웠다** (P0-2 2e) — prefix·metric 은 `ResolvedRecipe.search_config()` 가
# 정본이다. 전엔 여기 · eval_run · pipeline/runner **세 벌**이었다


def build_embedder(spec: "PipelineSpec", *, resolve: bool = True):
    """질의 임베더 — **색인과 같은 모델이어야 한다.**

    🔴 **왜 여기로 모았나 — `[실측 2026-09-15]`.** `OllamaEmbedder(model="bge-m3")` 가
    **여섯 파일에 하드코딩**돼 있었다. 그래서 `RAGKIT_EMBED_MODEL=qwen3…` 로 색인해놓고
    질의는 bge-m3 로 임베딩해 **다른 공간을 검색**했다.

    `check_compatible`(D-023)이 막아줘서 사고는 안 났지만, **막히지 않았다면
    그럴듯한 숫자가 나오고 전부 거짓**이었을 것이다. 게이트는 최후 방어선이지
    배선을 대신하지 않는다.
    """
    # 🔴 **기본값이 없다** (audit C4-A) — 해석 정본은 `identity.py` 하나다.
    # 전엔 여기와 `embed_run` 이 각자 `bge-m3` 를 들고 있었다: 한 곳만 고치면 자리만 옮긴다
    # 🔴 **spec 이 필수다** (P0-2 2e) — 전엔 안 주면 `RAGKIT_EMBED_MODEL` 을 읽었다(두 번째 통로)
    model = spec.embed_model
    # 🔴 **어댑터는 이름이 정한다** — 규칙을 이름에 실으면 **설정 한 곳만 바꿔도
    # 어댑터가 따라온다.**
    #   bge-m3 · qwen3-embedding:0.6b          → ollama
    #   nlpai-runs/KURE-v1 · Alibaba-NLP/gte-…  → HF(sentence_transformers)
    #   flag:BAAI/bge-m3                       → FlagEmbedding  ← sparse·ColBERT 를 여는 유일한 길
    #
    # ▲ **`flag:` 접두를 쓰는 이유** — `BAAI/bge-m3` 는 HF 이름이기도 하다. 이름만으로는
    # *같은 모델을 어느 런타임으로 돌릴지* 가릴 수 없고, 그 둘은 **다른 벡터를 낸다**
    # (`embedder_id` 가 달라 `check_compatible` 이 막는다 — 막히는 게 맞다).
    # 접두가 없으면 "BAAI/bge-m3 로 색인했는데 sparse 가 없다" 를 디버깅하게 된다
    if model.startswith("flag:"):
        from rag.embedders import FlagEmbedder
        return FlagEmbedder(model=model[len("flag:"):])
    if "/" in model:
        from rag.embedders import SentenceTransformersEmbedder
        emb = SentenceTransformersEmbedder(model=model)
        # ▲ HF 어댑터는 `_resolve_digest` 가 없다 — digest 를 모델 파일에서 만든다
        return emb
    from rag.embedders import OllamaEmbedder
    emb = OllamaEmbedder(model=model)
    if resolve:
        emb._resolve_digest()      # 캐시 키·호환성 검사에 digest 가 필요하다
    return emb


def embedder_meta(emb, config: dict[str, Any], dim: int) -> dict[str, Any]:
    """호환성 검사에 넘길 메타. **어댑터마다 다른 내부를 여기서 흡수한다.**

    🔴 **왜 필요한가 — `[실측 2026-09-15]` 같은 차이에 세 번 걸렸다.**
    `_digest`(ollama=속성 / HF=메서드) · `_resolve_digest`(HF 에 없음) ·
    `_resolved_model`(HF 에 없음, `model_name` 이다).

    **`EmbedderBase` 가 계약을 다 정의하지 않은 것이 근본 원인**이다 — 진입점이
    어댑터 내부를 직접 들여다보고 있었다. 계약을 넓히는 게 정답이지만 스키마 변경이라,
    지금은 **배선이 흡수**하고 그 사실을 여기 적어둔다. `[별건]`
    """
    dg = getattr(emb, "_digest", None)
    if callable(dg):
        dg = dg()
    pr = getattr(emb, "_precision", None)
    if callable(pr):
        pr = pr()
    rm = getattr(emb, "_resolved_model", None)
    model_id = rm() if callable(rm) else getattr(emb, "model_name", None) or getattr(emb, "model", "?")
    return {"model_digest": dg, "precision": pr, "dimension": dim,
            "embedder_id": emb.embedder_id, "model_id": model_id,
            "prefix": config.get("query_prefix", ""),
            "input_source": config.get("input_source", "content")}


# ── 색인 이름 규칙 ──────────────────────────────────────────────────────────
# 🔴 **정본은 `index_names.py` 다** — 거기 두는 이유가 그 파일 머리말에 있다
# (`exp_store` 가 의존성 없이 읽어야 한다). 여기서는 **다시 내보내기만** 한다.
# 복사하면 두 곳이 어긋나고, 어긋나면 Runner 가 만드는 색인과 Store 가 읽는 이름이 달라진다
from index_names import (INDEX_RUNS, header_axis,          # noqa: E402,F401
                         index_run_for, required_fields)


def pop_sparse(emb) -> list[dict] | None:
    """마지막 `embed()` 의 sparse 를 꺼낸다. **진입점이 어댑터 내부를 보지 않게** (D-051).

    sparse 를 내는 어댑터는 지금 `flag` 하나다. 다른 어댑터는 `last_sparse` 가 없고
    그때는 `None` — *"안 만들었다"* 다. **빈 리스트와 가른다**(빈 리스트는 계약 위반이라
    `flag.embed()` 가 이미 터뜨린다).

    `CachedEmbedder` 로 감싸여 있으면 안쪽을 따라간다. ▲ 단 캐시는 sparse 요청을
    **거부**하므로(`cached.py`) 실제로 이 경로가 sparse 를 들고 오는 일은 없다.
    """
    inner = getattr(emb, "base", emb)
    got = getattr(inner, "last_sparse", None)
    return list(got) if got else None


def pop_query_sparse(emb) -> dict | None:
    """마지막 `embed_query()` 의 sparse. 없으면 `None`. 같은 이유로 여기 둔다 (D-051)."""
    inner = getattr(emb, "base", emb)
    return getattr(inner, "last_query_sparse", None)


# 🔴 **`spec_from_args` 를 지웠다** (P0-2 2e) — argparse 결과 + env(`RAGKIT_TABLE_CHUNKER`·
# `REPEAT_HEADER`·`EMBED_MODEL`) + 자기 기본값(dedup `off` 등)을 섞어 `PipelineSpec` 을 만들었다.
# **recipe 밖의 세 번째 설정 통로**였다. 구성은 `resolve_recipe()` 하나에서 온다


def build_planner(resolved):
    """P0-8 capability gate 를 **recipe 에서** 만든다 (P-067 ⑧). `planner` 블록이 없으면 규칙 0 —
    전부 RETRIEVE, `decided_by="no_rules"`. 있으면 그 정책 파일을 읽는다(digest 는 `resolve()` 가 이미 대조했다).
    🔴 다른 경로로 규칙을 읽지 않는다 — 코퍼스 yaml 을 planner 가 몰래 읽으면 두 번째 설정 통로다."""
    from rag.query.planner import CapabilityPlanner
    if getattr(resolved, "planner", None) is None:
        return CapabilityPlanner([])
    return CapabilityPlanner.load(ROOT / resolved.planner.policy,
                                  expected_digest=resolved.planner.policy_digest)


def _dense(V, meta, by_id):
    """체인의 **기저** dense — 래퍼 없음. 이 파일 안에서만 쓴다(구체 클래스를 아는 자리는 여기 하나)."""
    return DenseExactRetriever(V, meta, by_id)


def query_space_of(spec: PipelineSpec) -> str:
    """질의가 어느 공간에 들어가나 — 호환성 경계가 **무엇을 대조할지** 가 여기서 정해진다 (F01)."""
    return ("dense" if spec.needs_dense_query() else
            "sparse" if spec.needs_sparse_query() else "lexical")


#: learned sparse(색인 artifact + 질의 sparse callback)를 **실제로 연결한** 러너. 지금은 `eval` 하나다.
SPARSE_WIRED_RUNNERS = ("eval",)


def require_sparse_support(spec: PipelineSpec, runner: str) -> None:
    """이 러너가 sparse 를 연결하지 않았으면 **시작 시점에** 선다 (리뷰 R02 · 2026-09-30).

    전엔 `query`·`answer` 가 sparse artifact 를 읽지 않아 `sparse artifact 가 없다` 로 섰다 —
    사용자는 **파일을 안 만든 줄** 안다. 연결 안 한 것은 연결 안 했다고 말한다.
    """
    if spec.needs_sparse_query() and runner not in SPARSE_WIRED_RUNNERS:
        raise SystemExit(
            f"✗ `{runner}` 는 retriever={spec.retriever} 를 아직 지원하지 않는다 — learned sparse 는 "
            f"{', '.join(SPARSE_WIRED_RUNNERS)} 에만 연결돼 있다. dense·bm25·hybrid 는 된다 (README 지원 범위)")


def guard(retr, meta, *, embedder, search_config: dict[str, Any] | None, query_space: str = "dense"):
    """검색기를 **호환성 경계**로 감싼다 — 첫 질의에서 색인 메타와 임베더 메타를 한 번 대조하고,
    어긋나면 안쪽은 한 번도 돌지 않는다. `embedder` 없이는 검색기를 내주지 않는다(우회 경로 0).
    예외는 `lexical`(BM25 단독) 하나 — 질의가 임베딩 공간에 안 들어가 대조할 임베더가 없다."""
    if query_space == "lexical":
        return CompatibilityGuard(retr, meta, None, query_space="lexical")
    if embedder is None:
        raise ValueError("🔴 질의 임베더 없이 검색기를 만들 수 없다 — 호환 검사(check_compatible)를 세울 수 없다. "
                         "`build_embedder(spec)` 결과를 `embedder=` 로 넘긴다")
    cfg = dict(search_config or {})
    return CompatibilityGuard(retr, meta, lambda dim: embedder_meta(embedder, cfg, dim),
                              query_space=query_space)


def build_dense(V, meta, by_id, *, embedder, search_config: dict[str, Any] | None = None):
    """진단용 **참조선** dense — 체인의 잎과 같은 부품을 경계로 감싸 내준다 (`fail_diag`·`model_compare`)."""
    return guard(_dense(V, meta, by_id), meta, embedder=embedder, search_config=search_config)


def build_retriever(spec: PipelineSpec, V, meta, by_id, *, strict: bool = True,
                    sparse: list[dict] | None = None, embedder=None,
                    search_config: dict[str, Any] | None = None, allow_unchecked: bool = False,
                    population_policy: str = POPULATION_POLICY):
    """스펙 → 조립된 검색기. **순서는 `stage_order()` 와 같다.**

    `strict` is retained for caller compatibility; unavailable rerankers always fail.
    "켰는데 결과가 같다" 가 가장 비싼 실패다.

    `sparse` 는 `load_sparse()` 가 읽은 learned sparse weights(행 순서 = `meta`).
    **`sparse_vec`·`hybrid_sparse` 에서만 쓴다** — 기본값 `None` 이라 기존 호출은 그대로다.

    🔴 **돌려주는 것은 호환성 경계로 감싼 체인이다** (2026-09-29). `embedder` 가 필수다 — 첫 질의에서
    색인 메타와 대조해 다른 공간이면 `IncompatibleArtifact` 로 서고 안쪽은 돌지 않는다. 러너는 이제
    `check_compatible` 을 몰라도 된다. `allow_unchecked=True` 는 **테스트 전용**이다(AST 테스트가 지킨다).
    """
    # Controlled vector-backed comparison: one candidate membership for every leaf and wrapper.
    if population_policy == LEXICAL_POPULATION:
        if (spec.retriever != "bm25" or spec.reranker != "none" or spec.mmr
                or V is not None or meta is not None or sparse is not None or embedder is not None):
            raise ValueError("lexical population requires BM25 without vector/model dependencies")
        by_id = lexical_chunks(by_id)
    elif population_policy == POPULATION_POLICY:
        if V is None or meta is None:
            raise ValueError("indexed population requires vector artifacts")
        by_id = indexed_chunks(meta, by_id)
    else:
        raise ValueError(f"unknown population policy: {population_policy}")
    # BM25 has no reason to instantiate the dense leaf.
    dense = _dense(V, meta, by_id) if spec.needs_dense_query() else None

    def _sparse_vec():
        if sparse is None:
            # 🔴 조용히 BM25 로 대체하지 않는다 — 그러면 "learned sparse 를 재봤다" 가
            # **사실이 아닌 채로** 런 결과에 남는다. 색인이 없으면 여기서 죽는 게 맞다
            raise ValueError(
                f"retriever={spec.retriever} 인데 sparse artifact 가 없다 — "
                f"recipe 의 embed_model 이 `flag:` 이고 `embedding.representations` 에 sparse 가 있는 "
                f"recipe 로 `./run.sh embed <문서> --recipe <id>` 했는지, index_run 이 그 색인을 가리키는지 확인한다")
        return SparseVectorRetriever(sparse, meta, by_id)

    r = (dense if spec.retriever == "dense" else
         BM25Retriever(by_id) if spec.retriever == "bm25" else
         _sparse_vec() if spec.retriever == "sparse_vec" else
         HybridRRFRetriever(dense, _sparse_vec(), k=spec.rrf_k, candidate_k=spec.candidate_k)
         if spec.retriever == "hybrid_sparse" else
         HybridRRFRetriever(dense, BM25Retriever(by_id), k=spec.rrf_k, candidate_k=spec.candidate_k))

    def _filter(x):
        from rag.query import FilterResolver
        return FilteredRetriever(x, FilterResolver.load(ROOT / spec.filter_config, expected_digest=spec._filter_config_digest), by_id,
                                 mode=spec.filter_mode, soft_penalty=spec.soft_penalty,
                                 overfetch=spec.filter_overfetch)

    def _lane(x, mode):
        return LaneFilteredRetriever(
            x, by_id, mode=mode,
            # 쉼표 문자열 → 튜플. 스펙이 문자열인 이유는 CLI·YAML 을 그대로 받기 위해서다
            lanes=tuple(s.strip() for s in spec.lane_filter_lanes.split(",") if s.strip()),
            soft_penalty=spec.soft_penalty, overfetch=spec.lane_overfetch)

    if spec.lane_filter == "exclude":       # 후보를 **없앤다** → 리랭커 앞
        r = _lane(r, "exclude")

    if spec.filter_mode == "hard":          # 후보를 **없앤다** → 리랭커 앞
        r = _filter(r)

    if spec.reranker != "none":
        # 🔴 무거운 의존성은 여기서만 끌어온다 (D-036). reranker=none 경로는 가벼워야 한다
        from rag import registry
        import rag.rerankers                                            # noqa: F401  등록 부수효과
        cls = registry.get("reranker", spec.reranker)
        cap = cls.capability()
        if not cap["available"]:
            raise SystemExit(f"🔴 리랭커 {spec.reranker} 를 쓸 수 없다 — {cap['reason']}")
        if getattr(cls, "reranker_id", None) != spec.reranker:
            raise ValueError("configured reranker does not match registered component identity")
        r = RerankedRetriever(r, cls(), by_id, candidate_k=spec.candidate_k)

    # ── 여기부터 전부 리랭커 뒤 — 순위를 바꾸는 층 (D-033) ──────────────
    # 🔴 **순서는 `stage_order()` 가 정한다.** 아래 차례가 그것과 어긋나면
    # `assert_wiring_matches_spec()` 이 터진다 — 이제 **실제로 대조한다**
    if spec.lane_filter == "soft":          # 순위만 바꾼다 → 리랭커 뒤
        r = _lane(r, "soft")

    if spec.filter_mode == "soft":
        r = _filter(r)

    if spec.dedup != "off":
        # 🔴 분해 **앞**이다 — 뒤에 두면 축 값별 통을 채운 뒤 지워 **다양성을 깎는다**(D-034 함정)
        r = DedupedRetriever(r, by_id, overfetch=spec.dedup_overfetch)

    if spec.decompose:
        from rag.query import FilterResolver
        r = DecomposedRetriever(r, FilterResolver.load(ROOT / spec.filter_config, expected_digest=spec._filter_config_digest), by_id,
                                per_value_k=spec.per_value_k or None,
                                # 리랭커 뒤라 후보 풀이 이미 top_k 로 좁다. 넉넉히 받는다
                                fetch=spec.candidate_k)

    if spec.mmr:
        # 색인 벡터를 재사용한다 — 새로 임베딩하지 않는다. **행 순서가 계약이다**
        vecs = {m.chunk_id: V[i] for i, m in enumerate(meta)}
        r = MMRRetriever(r, vecs, lambda_=spec.mmr_lambda,
                         candidate_k=spec.candidate_k, similarity=spec.mmr_sim)

    assert_wiring_matches_spec(spec, r)     # 🔴 조립 직후 대조한다. 돌기 전에 터진다
    if allow_unchecked and embedder is None:
        return r                            # 테스트·장난감 — 실행 러너는 여기 못 온다
    return guard(r, meta if meta is not None else [], embedder=embedder, search_config=search_config,
                 query_space=query_space_of(spec))


def describe(spec: PipelineSpec, retr) -> str:
    """사람이 읽는 한 줄. 네 진입점이 **같은 문장**을 찍게 한다. 호환성 경계는 벗기고 체인을 보인다."""
    retr = unguard(retr)
    return (f"■ 검색기 — {retr.retriever_id} ({retr.representation})"
            f" · 재작성 {'on' if spec.rewrite else 'off'}"
            f" · 분해 {'on' if spec.decompose else 'off'}"
            f" · 필터 {spec.filter_mode}"
            f" · 리랭커 {spec.reranker}"
            f" · MMR {(spec.mmr_sim + ' λ=' + str(spec.mmr_lambda)) if spec.mmr else 'off'}"
            f" · 중복제거 {spec.dedup}"
            f" · lane {spec.lane_filter}"
            f"{'(' + spec.lane_filter_lanes + ')' if spec.lane_filter != 'off' else ''}"
            f" · candidate_k {spec.candidate_k}")


# ── 선언 ↔ 조립 대조 ────────────────────────────────────────────────────
# 🔴 **이 함수가 없던 동안 `wiring.py` 문서는 거짓말을 하고 있었다**
# (`[리뷰 지적 2026-09-15]`). 주석으로 맞춰두는 것과 코드가 대조하는 것은 다르다.

# 데코레이터 `retriever_id` → `stage_order()` 의 단계 이름
_STAGE_OF = {
    "dense_exact": "retrieve:dense", "bm25": "retrieve:bm25",
    "sparse_vec": "retrieve:sparse_vec",
    # ▲ `hybrid_rrf` 는 여기 없다 — **한 부품이 두 단계**라 `chain_of` 가 구성원을 보고 가른다
    "deduped": "post:dedup_exact", "decomposed": "post:decompose", "mmr": "post:mmr",
}


def unguard(retr):
    """호환성 경계를 벗긴 진짜 체인. 경계가 아니면 그대로."""
    return getattr(retr, "guarded", retr)


def chain_of(retr) -> list[str]:
    """조립된 검색기를 **안쪽부터** 훑어 단계 이름 목록으로. `self.base` 를 따라 내려간다."""
    out: list[str] = []
    node = unguard(retr)
    while node is not None:
        rid = getattr(node, "retriever_id", "?")
        if rid == "hybrid_rrf":
            # 🔴 **같은 부품이 dense+BM25 일 수도 dense+learned sparse 일 수도 있다.**
            # `retriever_id` 만 보면 둘이 구분되지 않아 `hybrid_sparse` 를 돌려도
            # 체인이 `retrieve:hybrid` 라 보고하고 **선언과 어긋나 터진다**
            dense_id = getattr(getattr(node, "dense", None), "retriever_id", None)
            sub = getattr(getattr(node, "sparse", None), "retriever_id", None)
            if dense_id != "dense_exact" or sub not in ("bm25", "sparse_vec"):
                raise ValueError("invalid hybrid child component identity")
            out.append("retrieve:hybrid_sparse" if sub == "sparse_vec" else "retrieve:hybrid")
        elif rid == "reranked":
            name = getattr(getattr(node, "reranker", None), "reranker_id", None)
            if not name:
                raise ValueError("missing reranker component identity")
            out.append(f"rerank:{name}")
        elif rid == "lane_filtered":
            # `filtered` 와 같은 사정 — exclude 는 리랭커 앞, soft 는 뒤 (D-033)
            out.append("retrieve:lane_exclude" if getattr(node, "mode", None) == "exclude"
                       else "post:lane_soft")
        elif rid == "filtered":
            # 같은 부품이 mode 에 따라 다른 단계다 — hard 는 리랭커 앞, soft 는 뒤 (D-033)
            out.append("retrieve:filter_hard" if getattr(node, "mode", None) == "hard"
                       else "post:filter_soft")
        else:
            out.append(_STAGE_OF.get(rid, f"?:{rid}"))
        node = getattr(node, "base", None)
    out.reverse()
    return out


def assert_wiring_matches_spec(spec: PipelineSpec, retr) -> None:
    """**선언과 조립이 같은 순서인지 실행 전에 터뜨린다.**

    `stage_order()` 중 검색기 체인이 담당하는 단계(`retrieve:`·`rerank:`·`post:`)만 본다 —
    관문·질의 층은 `QueryPipeline` 이 돌리므로 체인에 없다.
    """
    want = [s for s in spec.stage_order()
            if s.startswith(("retrieve:", "rerank:", "post:"))]
    got = chain_of(retr)
    if want != got:
        raise ValueError(
            "🔴 선언과 조립이 어긋났다 (D-033·D-049)\n"
            f"   선언 `stage_order()` : {want}\n"
            f"   실제 조립            : {got}\n"
            "   **순서가 다르면 그 구성으로 잰 숫자는 무엇을 잰 것인지 알 수 없다.**")


# ── recipe → 실행 구성 (P0-2) ───────────────────────────────────────────
#: 🔴 **recipe 가 소유한 축을 바꾸던 환경변수** — recipe 로 옮긴 러너는 **받지 않는다.**
#: 조용히 무시하면 "env 를 줬는데 안 먹었다" 가 되고, 받으면 recipe 가 정본이 아니다 → 선다.
#: ▲ 러너마다 따로 두지 않는다 — 목록이 갈라지면 한 러너만 env 를 받는다
LEGACY_ALGO_ENV = ("RAGKIT_INDEX_RUN", "RAGKIT_EMBED_MODEL",
                   "RAGKIT_TABLE_CHUNKER", "RAGKIT_REPEAT_HEADER")


def reject_legacy_env(runner: str) -> None:
    legacy = [k for k in LEGACY_ALGO_ENV if os.environ.get(k)]
    if legacy:
        raise SystemExit(
            f"🔴 {legacy} 는 {runner} 구성에 더 이상 안 쓴다 — recipe 가 정본이다 (P0-2).\n"
            f"   recipe 를 고르거나(`--recipe`) 명시 override(`--index-run` 등)를 준다.\n"
            f"   조용히 무시하지 않는 이유: 무시하면 *\"env 를 줬는데 안 먹었다\"* 가 된다")


def resolve_recipe(ref: str, *, overrides: dict[str, Any], runtime: dict[str, Any], runner: str):
    """legacy env 거부 → `resolve()` → 한 줄 보고. **실패는 전부 선다.**

    `runner` 가 곧 실행 모드다(`RUN_MODES`) — runtime 의 `run_mode` 로 남는다.
    구성이 아니므로 해시에 안 들어간다: 같은 recipe 면 러너가 달라도 `resolved_hash` 가 같다.
    """
    from rag.pipeline.resolved import RecipeResolutionError, resolve
    reject_legacy_env(runner)
    try:
        r = resolve(ref, overrides=overrides, runtime={**runtime, "run_mode": runner})
    except RecipeResolutionError as e:
        raise SystemExit(f"🔴 recipe 해석 실패 — {e}")
    from rag.pipeline.support import validate_execution
    try:
        validate_execution(r, runner)
    except ValueError as exc:
        raise SystemExit(f"unsupported execution configuration: {exc}") from exc
    if runner != "embed" and (r.pipeline.rewrite or r.pipeline.filter_mode != "off"
                              or r.pipeline.decompose or runner in ("answer", "guard")):
        if r.filter_config_digest is None:
            raise SystemExit(f"required filter configuration missing: {r.pipeline.filter_config}")
    print(f"■ recipe — {r.recipe_id} · resolved {r.resolved_hash[:12]}"
          f" · retrieval {r.retrieval_hash[:12]} · override {r.overrides or '없음'}")
    return r


def resolve_from_run(run_path, *, runner: str, recipe: str | None = None):
    """🔴 **진단 러너용** — 진단할 런이 **실제로 쓴 구성**을 되살린다 (P0-2 2e).

    런 옆의 구성 기록 — eval 은 `<런>.spec.json` 의 `_resolved`, answer 는 `<런>.resolved.json` —
    에서 recipe id 와 override 를 읽어 다시 풀고 **기록된 resolved_hash 와 대조한다.** 그 사이
    recipe 가 바뀌었으면 선다 — 다른 구성으로 진단하면 그 진단은 무효다.

    기록이 없는 런(P0-2 이전)은 `recipe` 를 **명시해야** 한다 — 그땐 "그 런이 이 구성이었다" 는
    **사람의 주장**이고, 그 사실을 runtime 에 남긴다. 둘 다 있으면 대조한다.
    진단 러너가 **자기 구성을 만들 자리가 없게** 하는 것이 요점이다.
    """
    import json
    from pathlib import Path
    rec: dict = {}
    for side, pick in ((Path(str(run_path) + ".spec.json"), lambda d: d.get("_resolved")),
                       (Path(str(run_path) + ".resolved.json"), lambda d: d)):
        if side.is_file():
            rec = pick(json.loads(side.read_text(encoding="utf-8"))) or {}
            if rec.get("recipe_id"):
                break
    if not rec.get("recipe_id"):
        if not recipe:
            raise SystemExit(f"🔴 {run_path} 옆에 구성 기록이 없다(P0-2 이전 런) — 이 런의 구성을 모른다. "
                             f"`--recipe <id>` 로 **명시**하거나 recipe 로 다시 낸 런을 진단한다")
        return resolve_recipe(recipe, overrides={}, runner=runner,
                              runtime={"diagnosed_run": str(run_path),
                                       "config_source": "asserted_by_user (런에 기록 없음)"})
    if recipe and recipe != rec["recipe_id"]:
        raise SystemExit(f"🔴 --recipe {recipe} ≠ 런이 기록한 recipe {rec['recipe_id']}")
    r = resolve_recipe(rec["recipe_id"], overrides=rec.get("overrides") or {},
                       runtime={"diagnosed_run": str(run_path), "config_source": "run_record"},
                       runner=runner)
    if r.resolved_hash != rec.get("resolved_hash"):
        if "identity_scheme" not in rec and r.legacy_resolved_hash == rec.get("resolved_hash"):
            import warnings
            warnings.warn("historical identity lacks filter content digest; replay is not certified",
                          RuntimeWarning, stacklevel=2)
            return r
        raise SystemExit(
            f"🔴 런이 쓴 구성을 재현하지 못했다 — 기록 {str(rec.get('resolved_hash'))[:12]} ≠ "
            f"지금 {r.resolved_hash[:12]}. recipe `{rec['recipe_id']}` 가 그 뒤에 바뀌었다")
    return r
