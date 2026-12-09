"""골든셋으로 검색을 채점한다 — **첫 실측 러너**.

```
./run.sh eval --recipe mgmt-slides-v1            # 구성은 전부 recipe 에서 (P0-2)
./run.sh eval --recipe mgmt-slides-v1 --top-k 20 # 준 축만 덮는다 → 사이드카 overrides 에 남는다
./run.sh eval --recipe <id> --split heldout --unlock-reason "..."   # 🔴 봉인 해제 — 기록이 남는다
```

🔴 **`RAGKIT_INDEX_RUN`·`EMBED_MODEL`·`TABLE_CHUNKER`·`REPEAT_HEADER` 를 주면 선다** (P0-2 2b).

**판본 5개 artifact 를 하나로 합쳐서 검색한다.** 실제 사용은 코퍼스 전체를 대상으로 하고,
판본을 가르는 것은 검색이 해야 할 일이지 우리가 미리 갈라줄 일이 아니다 (G-12·G-13).

🔴 **질의 문자열을 직접 조작하지 않는다** — `embed_query()` 를 탄다 (D-023).
"""
from __future__ import annotations

import argparse
import collections
import os
import json
import sys
from pathlib import Path

import numpy as np

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry                                                  # noqa: E402
from rag.evaluation import load_golden                                    # noqa: E402
from rag.indexes.population import (indexed_chunks, population_record, lexical_chunks,
                                    POPULATION_POLICIES, LEXICAL_POPULATION)
from rag.indexes.artifact import read_artifact
from rag.evaluation.retrieval import (EVALUATOR_VERSION, FailureStage, Hit,  # noqa: E402
                                      evidence_identity_matches, match_evidence, score_cases)
from rag.retrievers import IncompatibleArtifact                     # noqa: E402
from rag.pipeline import PipelineSpec, QueryPipeline                      # noqa: E402
from wiring import (build_planner, build_embedder, build_retriever, describe,   # noqa: E402
                    pop_query_sparse,
                    resolve_recipe)              # noqa: E402
from rag.schema.case import CaseSplit, CaseStatus                          # noqa: E402
from rag.indexes import (check_chunk_compatibility, check_chunk_content,   # noqa: E402
                         check_no_duplicate_chunk_ids)
from rag.schema.embedding import EmbeddingResult                          # noqa: E402
import rag.rerankers                                                      # noqa: E402,F401
# ▲ 최상단 import 지만 **torch 를 끌어오지 않는다** — 어댑터가 지연 import 한다.
# 등록이 먼저 돼야 `--reranker` 의 선택지 목록을 argparse 가 낼 수 있다

# 🔴 **코퍼스 목록을 박지 않는다** (P-023). 정본은 `_corpus.documents()` 하나다 —
# 앞 판은 **앞 코퍼스의 판본 5개**를 들고 있었고, 새 코퍼스를 넣어도 그 목록이 이겼다.
# ▲ **import 시점에 터뜨리지 않는다** — 그러면 `--help` 조차 못 쓴다.
# 비어 있으면 `load_index()` 가 **무엇이 없는지 말하며** 터진다 (P-026)
def _corpus_documents() -> list[str]:
    from _corpus import CorpusEmpty, documents
    try:
        return documents()
    except CorpusEmpty:
        return []


EDITIONS = _corpus_documents()
# 🔴 **색인 artifact 접두어.** 청킹 실험은 **새 접두어로 색인**하고 `R2-*` 는 그대로 둔다
# — 언제든 되돌아갈 수 있어야 한다 (EXP-CHUNK-001).
# ▲ **`RAGKIT_TABLE_CHUNKER` 와 반드시 같이 맞춰야 한다** — `load_index()` 가
# 벡터(artifact)와 청크(`chunk_probe` 재실행)를 **합치기 때문**이다. 둘이 어긋나면
# chunk_id 가 안 맞아 **조용히 빈 색인**이 된다
# 🔴 **기본값을 없앴다** (audit C4-A) — `[09-21 실측]` 기본 `R2` 라 정정 레인(R3)을 쓰려면
# 매번 환경변수를 줘야 했고 **안 주면 조용히 다른 색인을 썼다**. 그게 C4 의 비용이다
# 🔴 **모듈 전역이 아니다** (P0-2 2b) — 전엔 `INDEX_RUN = identity.index_run()` 이 import 시점에
# 돌아서 **recipe 로 부를 때도 환경변수를 요구**했다. 이제 `eval_run` 은 `ResolvedRecipe` 에서
# 받고, 이 모듈을 import 하는 옛 러너 넷(answer·guard·pipe_check·fail_diag)만 인자 없이 불러
# env 경로를 탄다 — 그 넷은 2c 에서 옮긴다
# legacy env 거부 목록·해석은 `wiring.resolve_recipe` 하나다 — 러너마다 두면 갈라진다
# 🔴 `CONFIG` 리터럴을 지웠다 (P0-2 2e) — `ResolvedRecipe.search_config()` 가 정본이다


def evidence_in_index(e, indexed) -> bool:
    """Check actual indexed membership, with source identity."""
    return any(evidence_identity_matches(e, document_id=c.document_id, edition=c.edition)
               and match_evidence(e, c.content) for c in indexed.values())


def require_indexes(editions: list[str], index_run: str):
    from _corpus import IndexMissing
    if not editions or len(set(editions)) != len(editions):
        raise IndexMissing("requested index documents must be nonempty and unique")
    missing = [ed for ed in editions if not (ROOT / "index" / f"{index_run}-{ed}").is_dir()]
    if missing:
        raise IndexMissing(f"requested index missing: {missing} (run={index_run})")


def load_index(editions: list[str], resolved):
    """판본별 artifact 를 **하나로 합친다.** 행 순서가 계약이므로 순서를 지켜 이어붙인다.

    🔴 **`ResolvedRecipe` 가 필수다** (P0-2 2e) — 색인 이름과 청커 축(재생성)을 거기서만 받는다.
    전엔 인자를 안 주면 `RAGKIT_INDEX_RUN`·`TABLE_CHUNKER`·`REPEAT_HEADER` 를 읽었다(두 번째 통로).
    """
    from _corpus import load_artifact
    INDEX_RUN = resolved.index_run
    chunk_args = resolved.chunk_args()
    Vs, meta, by_id, excluded = [], [], {}, []
    require_indexes(editions, INDEX_RUN)
    for ed in editions:
        art = ROOT / "index" / f"{INDEX_RUN}-{ed}"
        V, rows, _ = read_artifact(art)
        # 🔴 **설정 수준 출처 대조** (P0-2 2e) — 색인이 자기를 만든 구성의 `build_hash` 를 들고
        # 있으면 지금 recipe 와 대조한다. 옛 색인(frozen R4 등)엔 없다 → 아래 본문 대조
        # (`check_chunk_content`, 내용 수준)만 남는다. **둘 중 하나는 반드시 걸린다**
        prov_p = art / "provenance.json"
        built = (json.loads(prov_p.read_text(encoding="utf-8")).get("build")
                 if prov_p.exists() else None)
        if built and built.get("build_hash") != resolved.build_hash:
            from rag.indexes import IndexCompatibilityError
            raise IndexCompatibilityError(
                f"색인 빌드 구성 ≠ 지금 recipe — {art.name}: "
                f"build {str(built.get('build_hash'))[:12]} ≠ recipe {resolved.build_hash[:12]} "
                f"(빌드 recipe {built.get('recipe_id')} · override {built.get('overrides')})")
        if Vs and V.shape[1] != Vs[0].shape[1]:
            from rag.indexes import IndexCompatibilityError
            raise IndexCompatibilityError(f"{art.name}: cross-document vector dimension mismatch")
        Vs.append(V)
        meta += [EmbeddingResult(**{k: v for k, v in r.items() if k != "row_index"}) for r in rows]
        ex = art / "excluded.jsonl"
        if ex.exists():
            excluded += [json.loads(l) for l in ex.read_text().splitlines() if l.strip()]

        # 레인 파일이 선언한 문서 id — 아래 `c.edition` 이 이걸 쓴다
        doc_id = load_artifact(ed, warn_drift=False).document_id
        # 🔴 `runpy` 를 걷어냈다 `[09-21 audit C1]` — 전엔 `sys.argv` 를 덮어쓰고
        # 출력을 삼킨 뒤 전역에서 꺼냈다. 조립 정본은 `rag/chunkers/build.py`
        from chunk_probe import probe
        gen = probe(ed, chunk_args=chunk_args)[0].chunks
        seen_before = set(by_id)              # 이 판본을 넣기 전까지의 chunk_id (L2 대조용)
        # 🔴 **구성 불일치를 여기서 세운다** (별건 A) — 벡터는 artifact 에서 읽고 청크는
        # 방금 다시 만들었다. `RAGKIT_INDEX_RUN` 과 `RAGKIT_TABLE_CHUNKER`·
        # `RAGKIT_REPEAT_HEADER` 가 서로 다른 구성을 가리키면 `chunk_id` 가 안 맞아
        # 조인이 비고, 그게 **에러가 아니라 "검색 실패"로 위장한다**
        check_chunk_compatibility({r["chunk_id"] for r in rows},
                                  {c.chunk_id for c in gen},
                                  index_run=INDEX_RUN, edition=ed,
                                  hint="recipe 의 index_run 과 table_chunker·"
                                       "repeat_header 가 서로 다른 구성을 가리킨다. "
                                       "artifact 를 만든 구성으로 맞춘다")
        # 🔴 **id 가 맞아도 본문이 다를 수 있다** (P0-2 2b) — `repeat_header` 만 다르면
        # id 100/100 · 본문 34/100 이었다. 임베딩한 문자열의 해시로 대조한다
        gen_by_id = {c.chunk_id: c for c in gen}
        check_chunk_content(rows, gen_by_id, index_run=INDEX_RUN, edition=ed,
                            hint="청커 축(table_chunker·repeat_header)이 이 artifact 를 "
                                 "만든 구성과 다르다")
        for c in gen:
            # 🔴 청커가 `edition` 을 채우지 않는다 — `rag/chunkers/strategies/` 가 동결(🔒)이라
            # 색인을 조립하는 이 자리에서 채운다. 안 채우면 `Hit.edition` 이 None 이 되고,
            # `score_case` 의 판본 가드(`e.edition != h.edition`)가 **한 번도 안 걸린다** →
            # gold 를 아무 판본 청크에서나 맞춘다(G-13·G-14 가 잡으려던 것). `in_index` 도
            # `by_ed` 조회가 빗나가 fallback 으로 전 판본 1,898청크를 훑는다.
            # `[실측 2026-09-15]` 이 결함으로 통과 24건 중 **7건**이 판본 불일치 매칭이었다
            # 🔴 **파일명이 아니라 파싱본이 선언한 문서다** `[2026-09-21]`.
            # `ed` 는 `corpus/parsed/` 의 **파일 이름**(= 레인)이고, gold 는 **문서**에 붙는다
            # (RUNBOOK §2). 정정 파싱본을 두 번째 레인으로 넣자 **12건 중 11건이
            # `wrong_version`** 으로 죽었다 — 같은 문서인데 레인 이름이 달라서다.
            # `export_elements` 와 같은 병이고 여기가 세 번째 자리였다
            c.edition = doc_id
            by_id[c.chunk_id] = c
        # 🔴 **레인 간 chunk_id 겹침은 여기서 선다** (P0-4a L2) — 같은 document_id 의 레인 둘이
        # 한 런에 들면 위 대입이 앞 레인을 조용히 덮는다. 위 루프가 대입하기 전에 잡아야 하므로
        # 판본을 넘기기 **전**의 `by_id` 와 이 판본의 id 를 대조한다
        check_no_duplicate_chunk_ids(seen_before, (c.chunk_id for c in gen),
                                     index_run=INDEX_RUN, edition=ed)
    return np.vstack(Vs), meta, by_id, excluded


def load_retrieval_population(editions: list[str], resolved, *, parsed_dir: Path | None = None):
    """Explicitly select vector-backed or reconstructed lexical candidates."""
    if resolved.population_policy != LEXICAL_POPULATION:
        if parsed_dir is not None:
            raise ValueError("custom parsed directory is supported only for lexical population")
        return load_index(editions, resolved)
    from _corpus import load_lexical_document, lexical_document_metadata, CorpusEmpty
    from rag.chunkers import build_chunks
    if not editions or len(set(editions)) != len(editions):
        raise CorpusEmpty("lexical documents must be nonempty and unique")
    by_id = {}
    metadata = lexical_document_metadata(parsed_dir)
    for ed in editions:
        art, elements, outline = load_lexical_document(ed, parsed_dir=parsed_dir, metadata=metadata)
        chunks = build_chunks(elements, outline, **resolved.chunk_args()).chunks
        if not chunks:
            raise ValueError(f"lexical document produced no chunks: {ed}")
        for c in chunks:
            if c.document_id != art.document_id:
                raise ValueError(f"lexical document identity mismatch: {ed}")
            if c.chunk_id in by_id:
                raise ValueError(f"duplicate lexical chunk ID: {c.chunk_id}")
            by_id[c.chunk_id] = c
    lexical_chunks(by_id)  # fail explicitly if no searchable content
    return None, None, by_id, []


def load_sparse(editions: list[str], meta, *, index_run: str) -> list[dict]:
    """learned sparse weights 를 판본 순서대로 이어붙인다. **행 순서가 `meta` 와 같아야 한다.**

    🔴 **`load_index()` 의 반환을 넓히지 않은 이유** — 이 함수를 4-tuple 로 언패킹하는
    진입점이 **다섯 곳**(eval·answer·guard·pipe_check·fail_diag)이다. 5-tuple 로 바꾸면
    전부 고쳐야 하고 하나를 빠뜨리면 터진다. sparse 가 필요한 진입점만 이걸 부른다.

    ▲ **`chunk_id` 로 대조한다** — 행 번호만 맞으면 "맞다" 고 믿을 수 없다.
    판본을 건너뛴 색인(`load_index` 의 *색인 없음* 경로)과 섞이면 행이 밀리고,
    그러면 엉뚱한 청크에 점수를 주면서 **점수는 멀쩡해 보인다**.
    """
    INDEX_RUN = index_run
    rows: list[dict] = []
    require_indexes(editions, INDEX_RUN)
    for ed in editions:
        art = ROOT / "index" / f"{INDEX_RUN}-{ed}"
        _, _, got = read_artifact(art, require_sparse=True)
        rows += got

    if len(rows) != len(meta):
        raise ValueError(f"sparse {len(rows)}행 ≠ 색인 {len(meta)}행 — 색인 런이 어긋났다")
    bad = [(i, m.chunk_id, r["chunk_id"]) for i, (m, r) in enumerate(zip(meta, rows))
           if m.chunk_id != r["chunk_id"]]
    if bad:
        raise ValueError(f"sparse 행 순서가 색인과 다르다 — 첫 불일치 {bad[0]} (외 {len(bad)-1}건)")
    return [r["weights"] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    # 🔴 **구성의 정본은 recipe 다** (P0-2 2b). 아래 알고리즘 인자는 전부 `default=None` —
    # `None` 은 "안 줬다" 이고 recipe 값이 선다. **준 것만** recipe 를 덮고, 덮은 축은
    # 사이드카의 `_resolved.overrides` 에 남는다. 호출 인자(골든셋·split·출력·pass@)는
    # recipe 가 아니다 — 구성이 아니라 *무엇으로 채점하나* 다
    ap.add_argument("--recipe", required=True,
                    help="recipe id(`recipes/<id>.json`) 또는 경로. 예: mgmt-slides-v1")
    ap.add_argument("--parsed-dir", default=None, type=Path,
                    help="explicit parsed corpus directory (lexical mode only)")
    ap.add_argument("--population-policy", default=None, choices=POPULATION_POLICIES,
                    help="indexed-candidates-v1 (default) or model-free lexical-reconstructed-v1")
    ap.add_argument("--index-run", default=None,
                    help="색인 접두어 override. 안 주면 recipe 의 index_run")
    # 🔴 **빌드 축 override** (2d) — 스윕이 청커·모델을 바꿀 때 쓴다. 이 셋은 색인을 만든
    # 구성이라, 바꾸면 `--index-run` 도 그 구성의 색인을 가리켜야 한다. 안 맞으면
    # `load_index` 의 본문 대조(input_hash)·검색기 경계의 호환 검사가 **선다**
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--table-chunker", default=None, choices=["block", "record", "both"])
    ap.add_argument("--repeat-header", default=None, choices=["on", "off"])
    # ▲ 전엔 기본값이 **없는 파일**(`corpus/golden.jsonl`)이라 명시 없이는 못 돌았다 `[09-28 실측]`
    ap.add_argument("--golden", default=None,
                    help="골든셋 JSONL. 판 이름은 <파일>.version 에서 읽는다")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--pass-at", type=int, default=5)
    ap.add_argument("--min-status", default="reviewed", choices=[s.value for s in CaseStatus])
    # 🔴 **heldout 은 봉인이다.** `loader.load_golden` 이 사유 없는 해제를 막는다
    # (`PermissionError`). 여기는 그 관문에 **사유를 전달하는 통로**일 뿐이다 —
    # 막는 책임을 CLI 로 내리지 않는다. 해제는 `corpus/unlocks.jsonl` 에 append 된다
    ap.add_argument("--split", default=CaseSplit.DEV.value,
                    choices=[s.value for s in CaseSplit],
                    help="기본 dev. heldout 은 --unlock-reason 이 있어야 열린다")
    ap.add_argument("--unlock-reason", default="",
                    help="heldout 봉인 해제 사유. **왜 지금 여는지** 를 적는다")
    ap.add_argument("--out", default="")
    # 🔴 검색기를 바꾸는 축. **축 하나만 움직인다** — 청킹·임베딩·골든셋은 그대로다
    # 🔴 **두 축을 분리한다.** `--retriever` 는 후보를 만드는 축, `--reranker` 는 세우는 축.
    # 전에는 `rerank_hybrid` 처럼 한 문자열에 둘을 섞었다 — 그러면 "hybrid 를 바꿨나
    # 리랭커를 바꿨나" 를 이름만 보고 못 가른다. 축을 섞으면 비교가 성립하지 않는다
    # 🔴 **`sparse_vec`·`hybrid_sparse` 는 여기(검색 평가)에서만 열린다.**
    # `answer_run`·`fail_diag` 는 아직 `build_retriever` 에 sparse 를 안 넘긴다 —
    # 거기서 열면 "sparse artifact 가 없다" 로 터진다. **열기 전에 그쪽 배선을 먼저 한다**
    ap.add_argument("--retriever", default=None,
                    choices=["dense", "bm25", "hybrid", "sparse_vec", "hybrid_sparse"])
    ap.add_argument("--reranker", default=None,
                    help="none | " + " | ".join(sorted(registry.available("reranker")["reranker"])))
    # 후보를 몇 개 받아 리랭커에 넘길 것인가. **이 값이 리랭킹의 상한이다** —
    # 리랭커끼리 비교할 때 이 값이 다르면 리랭커 비교가 아니라 후보 수 비교가 된다
    ap.add_argument("--candidate-k", type=int, default=None)
    # 🔴 **질의와 무관한 필터다** — `--filter` 는 질의에서 뽑은 축, 이건 색인의 성질.
    # `exclude` 는 리랭커 앞, `soft` 는 뒤 (D-033) — 자리는 `stage_order()` 가 정한다
    ap.add_argument("--lane-filter", default=None, choices=["off", "soft", "exclude"],
                    help="깎을 lane 을 후보에서 버리거나(exclude) 순위에 벌점(soft)")
    ap.add_argument("--lane-filter-lanes", default=None,
                    help="깎을 lane, 쉼표 구분. **코퍼스마다 다시 재서 정한다**")
    # MMR — 다양성 축. **리랭커와 독립이다** (리랭커 뒤에 얹을 수도, 단독으로도 쓴다)
    # 🔴 메타데이터 필터 — **검색보다 앞이라 더 위험하다.** 틀리면 정답이 후보에서 사라진다
    # 🔴 분해 — 축 값이 여러 개면 값마다 따로 찾아 라운드로빈으로 합친다.
    # **필터와 다른 층이다**: 필터는 집합으로 좁히고, 분해는 한 값씩 찾는다
    # 🔴 재작성 — **검색 전에 질의 문장을 고친다.** 축 하나다
    # ▲ on/off 축은 `--x`/`--no-x` 둘 다 받는다 — recipe 가 켠 것을 CLI 에서 끌 수 있어야 한다
    ap.add_argument("--rewrite", action=argparse.BooleanOptionalAction, default=None,
                    help="질의 표기를 코퍼스 표기로 맞추고 동의어를 덧붙인다")
    ap.add_argument("--decompose", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--per-value-k", type=int, default=None, help="0=자동(top_k//값개수, 최소 2)")
    ap.add_argument("--filter", default=None, choices=["off", "hard", "soft"],
                    help="질의에서 축(판본 등)을 뽑아 후보를 줄인다(hard) 또는 벌점(soft)")
    ap.add_argument("--filter-config", default=None)
    ap.add_argument("--soft-penalty", type=int, default=None, help="soft 모드의 순위 벌점 칸수")
    # 후보 풀 값 (P-071) — recipe 가 정본, 여기는 override 만
    ap.add_argument("--rrf-k", type=int, default=None, help="hybrid RRF 의 k")
    ap.add_argument("--dedup-overfetch", type=int, default=None, help="dedup 이 top_k 의 몇 배를 받나")
    ap.add_argument("--filter-overfetch", type=int, default=None, help="축 필터가 top_k 의 몇 배를 받나")
    ap.add_argument("--lane-overfetch", type=int, default=None, help="lane 필터가 top_k 의 몇 배를 받나")
    # 🔴 중복 제거 — **기본 off** (D-042). 켜면 `top_k*2` 를 받아 지우고 자르므로
    # **중복 제거 + 후보 확대**가 섞인다. 결과를 "dedup 효과" 로만 읽지 않는다
    ap.add_argument("--dedup", default=None, choices=["off", "exact"],
                    help="완전 동일 청크를 지운다. 판본 간 유사는 **안 지운다**(D-042)")
    ap.add_argument("--mmr", action=argparse.BooleanOptionalAction, default=None, help="후보에서 중복을 깎아 고른다")
    ap.add_argument("--mmr-lambda", type=float, default=None,
                    help="1.0=관련도만 · 0.0=다양성만. 기본 0.7 은 관례값이고 실측 근거는 없다")
    # 🔴 무엇을 중복으로 볼 것인가. content 는 이 코퍼스에서 **역효과**가 확인됐다(로그 v7)
    ap.add_argument("--mmr-sim", default=None, choices=["content", "meta"],
                    help="content=내용 코사인 · meta=판본 일치(판본 커버리지를 넓힌다)")
    a = ap.parse_args()
    if a.parsed_dir is not None and (not a.golden or not a.out):
        ap.error("--parsed-dir requires explicit --golden and --out")
    a.golden = a.golden or str(ROOT / "corpus" / "golden" / "cases.migrated.jsonl")

    # ── 구성 — **recipe 하나에서 푼다** (P0-2 2b) ──────────────────────────
    # CLI 이름 → PipelineSpec 축. **이름이 다른 건 `filter` 하나뿐이다**
    overrides = {"index_run": a.index_run, "population_policy": a.population_policy,
                 "embed_model": a.embed_model,
                 "table_chunker": a.table_chunker, "repeat_header": a.repeat_header,
                 "top_k": a.top_k, "retriever": a.retriever,
                 "reranker": a.reranker, "candidate_k": a.candidate_k,
                 "lane_filter": a.lane_filter, "lane_filter_lanes": a.lane_filter_lanes,
                 "rewrite": a.rewrite, "decompose": a.decompose, "per_value_k": a.per_value_k,
                 "filter_mode": a.filter, "filter_config": a.filter_config,
                 "soft_penalty": a.soft_penalty, "dedup": a.dedup, "mmr": a.mmr,
                 "mmr_lambda": a.mmr_lambda, "mmr_sim": a.mmr_sim,
                 "rrf_k": a.rrf_k, "dedup_overfetch": a.dedup_overfetch,
                 "filter_overfetch": a.filter_overfetch, "lane_overfetch": a.lane_overfetch}
    resolved = resolve_recipe(a.recipe, overrides=overrides, runner="eval",
                              runtime={"golden": str(a.golden), "split": a.split,
                                       "min_status": a.min_status, "pass_at": a.pass_at,
                                       "out": a.out or None,
                                       "parsed_dir": str(a.parsed_dir.resolve()) if a.parsed_dir is not None else None})
    spec = resolved.pipeline_for("eval")
    top_k = spec.top_k
    if a.parsed_dir is not None and resolved.population_policy != LEXICAL_POPULATION:
        ap.error("--parsed-dir requires lexical population")

    # ── 골든셋 ──────────────────────────────────────────────────────────
    split = CaseSplit(a.split)
    # 🔴 **골든셋 파일명을 박지 않는다** — `cases.migrated.jsonl` 은 **앞 코퍼스** 이름이다.
    # 코퍼스마다 다르고, 인자로 열어두면 판을 나란히 놓고 비교할 수도 있다
    loaded = load_golden(a.golden,
                         split=split,
                         min_status=CaseStatus(a.min_status),
                         # 🔴 봉인은 **사유가 있을 때만** 열린다. 사유를 안 주고 heldout 을
                         # 부르면 loader 가 터진다 — 빈 결과로 조용히 넘어가지 않는다
                         unlock_heldout=bool(a.unlock_reason.strip()),
                         unlock_reason=a.unlock_reason or None,
                         # 경로는 **호출자가 준다** — 범용 코드가 코퍼스 자리를 알면 안 된다
                         unlock_log=(a.parsed_dir.parent if a.parsed_dir is not None else ROOT / "corpus") / "unlocks.jsonl")
    print(f"■ split — {split.value}")
    print(f"■ 골든셋 — {loaded.summary()}\n")

    # ── 색인 ────────────────────────────────────────────────────────────
    from _corpus import documents
    editions = documents(parsed_dir=a.parsed_dir) if a.parsed_dir is not None else _corpus_documents()
    V, meta, by_id, excluded = load_retrieval_population(editions, resolved, parsed_dir=a.parsed_dir)
    SEARCH = resolved.search_config()
    if V is None:
        print(f"■ lexical population — {len(by_id)} reconstructed chunks; no vector artifact")
    else:
        print(f"■ 색인 — {resolved.index_run} · 표청커 {spec.table_chunker}"
              f" · 반복헤더 {spec.repeat_header}"
              f" · {V.shape[0]}청크 · {V.shape[1]}차원 · 판본 {len(editions)}개"
              f" · **제외 {len(excluded)}건**(한도 초과)\n")

    # 🔴 색인과 같은 모델 (D-051). **recipe 의 embed_model** — 색인 행과의 대조는
    # 첫 질의에서 검색기 경계(`wiring.guard`)가 한다(모델이 다르면 선다)
    emb = build_embedder(spec) if spec.needs_dense_query() or spec.needs_sparse_query() else None

    # 색인에 gold 가 존재하는지 — `not_in_index` 를 가르는 근거
    indexed = lexical_chunks(by_id) if resolved.population_policy == LEXICAL_POPULATION else indexed_chunks(meta, by_id)
    population = population_record(indexed, by_id, policy=resolved.population_policy)
    print(f"■ candidate population: {population}")

    def in_index(e) -> bool:
        return evidence_in_index(e, indexed)

    # ── 배선 — **스펙 하나로 조립한다** ─────────────────────────────────
    # 🔴 전에는 이 자리에 `if` 나열 50줄이 있었고 **같은 것이 `answer_run`·`fail_diag`·
    # `pipe_check` 에 복사**돼 있었다. 단계를 하나 넣으려면 네 곳을 고쳐야 했고,
    # 실제로 세 곳의 축이 이미 갈라져 있었다(분해를 받는 곳 / 안 받는 곳).
    # 이제 순서 규약(D-033)은 `PipelineSpec.stage_order()` 가, 조립은 `wiring` 이 갖는다
    # 🔴 `spec_from_args(a)` 를 **안 부른다** — 그 함수는 env 와 자기 기본값을 섞는다.
    # 구성은 위에서 `resolve()` 가 이미 만들었다
    # learned sparse 는 **필요할 때만** 읽는다 — 없는 색인에서 터지지 않게
    sparse = (load_sparse(editions, meta, index_run=resolved.index_run)
              if spec.needs_sparse_query() else None)
    retr = build_retriever(spec, V, meta, by_id, sparse=sparse, embedder=emb, search_config=SEARCH,
                           population_policy=resolved.population_policy)
    print(describe(spec, retr) + "\n")

    # 🔴 **질의에 무엇을 만들라고 할지는 스펙이 정한다.** sparse 가 필요 없으면 요청하지 않는다 —
    # learned sparse 계산은 공짜가 아니라 dense 전용 런이 느려진다
    QCONF = ({**SEARCH, "representations": ["dense", "sparse"]}
             if spec.needs_sparse_query() else SEARCH)
    # 마지막으로 인코딩한 질의. **같은 질의를 두 번 인코딩하지 않기 위한 것**이다
    last_q = {"text": None}

    def embed_query(text: str) -> list[float]:
        """질의 임베딩. 색인과 같은 공간인지는 **검색기 경계**가 첫 질의에서 검사한다(`wiring.guard`)."""
        if emb is None:
            raise RuntimeError("lexical query must not request an embedding")
        q = emb.embed_query(text, QCONF)
        last_q["text"] = text
        return q

    def embed_query_sparse(text: str) -> dict | None:
        """질의의 learned sparse. **dense 를 이미 만들었으면 그때 나온 것을 꺼낸다.**

        🔴 **`sparse_vec` 단독이면 dense 경로를 안 탄다** — `runner` 가 `needs_dense_query()`
        가 False 면 `embed_query` 를 건너뛰기 때문이다. 그래서 여기서 **직전 질의를 대조해**
        안 탔으면 한 번 인코딩한다. 이 대조가 없으면 둘 중 하나가 된다:
        `hybrid_sparse` 에서 **같은 질의를 두 번 인코딩**하거나(비용 2배),
        `sparse_vec` 에서 **None 을 돌려줘 검색기가 터진다**.
        """
        if last_q["text"] != text:
            emb.embed_query(text, QCONF)
            last_q["text"] = text
        return pop_query_sparse(emb)

    # 검색기는 위에서 이미 조립했다 — 파이프라인이 다시 만들지 않게 그대로 돌려준다
    pipe = QueryPipeline(spec, root=ROOT, planner=build_planner(resolved), build_retriever=lambda _s: retr,
                         embed_query=embed_query, chunks_by_id=by_id, search_config=SEARCH,
                         # None 이 아니어야 하는 것은 스펙이 정한다 — runner 가 검사한다
                         embed_query_sparse=(embed_query_sparse
                                             if spec.needs_sparse_query() else None))

    def _to_hits(hits):
        """`RetrievalHit` → 채점기의 `Hit`. **채점기는 검색기를 모른다** — 이 변환이 경계다."""
        out = []
        for h in hits:
            c = by_id.get(h.chunk_id)
            out.append(Hit(rank=h.rank, chunk_id=h.chunk_id,
                           content=(c.content if c else h.content_preview),
                           facets=c.facets if c else {},
                           edition=c.edition if c else None,
                           document_id=c.document_id if c else None,
                           score=h.score, lane=c.lane.value if c else None))
        return out

    traces: list = []

    def search(query: str, k: int):
        # 🔴 재작성·관문·중복제거는 **파이프라인 안에서** 돈다. 여기서 다시 하지 않는다
        try:
            tr = pipe.run(query, run_id=query[:32])
        except IncompatibleArtifact as exc:
            # 경계가 첫 질의에서 세운다 — 검색은 한 번도 안 돌았다. 부분 결과 없이 끝낸다
            print(f"🔴 FAIL — 색인과 질의가 다른 공간이다: {exc}")
            sys.exit(1)
        traces.append(tr)
        return _to_hits(tr.hits[:k])


    # ── 채점 ────────────────────────────────────────────────────────────
    # 🔴 **골든셋 판을 결과에 싣는다** (RUNBOOK §6) — 없으면 어느 run 끼리
    # 비교 가능한지 알 수 없다. `load_golden` 이 계산한 것을 그대로 넘긴다 (P-028)
    run = score_cases(loaded.cases, search, top_k=top_k, pass_at=a.pass_at,
                      in_index=in_index, allowances=loaded.allowances,
                      golden_hash=loaded.golden_hash,
                      golden_version=loaded.golden_version)

    # ── 리포트 ──────────────────────────────────────────────────────────
    for result in run.cases:
        result.population_policy = population["policy"]
        result.candidate_ids_sha256 = population["candidate_ids_sha256"]

    s = run.summary()
    print(f"{'='*74}")
    print(f"  Level 2 — 기술통계  (top_k={top_k} · pass@{a.pass_at})")
    print(f"{'='*74}")
    scored = [c for c in run.cases if c.status != "skipped"]
    print(f"  채점 {len(scored)}건 · 통과 {s['passed']}  "
          f"Hit@1 {s['hit@1']} · @3 {s['hit@3']} · @5 {s['hit@5']} · @10 {s['hit@10']} · MRR {s['mrr']}")
    # 🔴 D-030 ③ — `Hit@k` 는 **첫 근거 하나**, `Recall@k` 는 **근거 집합의 몇 할**이다.
    # 둘을 병기한다. 지표를 조용히 갈아끼우지 않는다
    print(f"  {'':9}근거집합  "
          f"Recall@1 {s['recall@1']} · @3 {s['recall@3']} · @5 {s['recall@5']} · @10 {s['recall@10']}")
    print(f"  {'':9}전부회수  "
          f"All@1 {s['all@1']} · @3 {s['all@3']} · @5 {s['all@5']} · @10 {s['all@10']}"
          f"   ← `doc-hit all` 유형의 진짜 성패")
    print("  ▲ **기술통계다. Recipe 채택 근거로 쓰지 않는다** — case 단위 증거와 실패 유형을 본다\n")

    print("  ── 실패 유형 분해 (주 판정) ──")
    for stage, n in sorted(s.get("failure", {}).items(), key=lambda x: -x[1]):
        ids = [c.case_id for c in run.cases if c.failure_stage and c.failure_stage.value == stage]
        mark = "🔴" if stage == FailureStage.NOT_IN_INDEX.value else "▲"
        print(f"  {mark} {stage:22} {n:2}건  {ids}")

    print("\n  ── 유형별 (진단용 · 통계 근거 아님) ──")
    byt = collections.defaultdict(lambda: [0, 0])
    for c in scored:
        byt[c.type][1] += 1
        byt[c.type][0] += c.status == "pass"
    for t, (p, n) in sorted(byt.items(), key=lambda x: (x[1][0] / x[1][1], -x[1][1])):
        bar = "●" * p + "○" * (n - p)
        print(f"  {t:16} {p}/{n}  {bar}")

    print("\n  ── 무엇으로 맞췄나 ──")
    mb = collections.Counter(m.matched_by for c in run.cases for m in c.matched)
    lane = collections.Counter(f"{m.modality}→{m.hit_lane}" for c in run.cases for m in c.matched)
    print(f"  matched_by {dict(mb)}")
    print(f"  gold modality → 검색된 lane: {dict(lane.most_common(6))}")

    if run.allowances:
        print(f"\n  ▲ 허용된 것 (점수에 단서가 붙는다)")
        for x in run.allowances:
            print(f"     · {x}")

    out = Path(a.out) if a.out else ROOT / "runs" / "runs.eval.jsonl"
    # 🔴 **구성을 결과 옆에 남긴다** (D-042). `CaseResult` 에는 구성이 없어서,
    # 런 파일만 보고는 "어느 구성으로 낸 점수인가" 를 알 수 없었다 —
    # 오늘 `검색 29 vs 30` 기준선 혼선이 정확히 그래서 났다.
    # append 파일이라 헤더를 못 쓰므로 **사이드카**로 둔다
    # Never mix historical unversioned records and corrected evaluator output.
    if out.exists():
        with out.open(encoding="utf-8") as previous:
            for line in previous:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (record.get("evaluator_version") != EVALUATOR_VERSION
                        or record.get("population_policy") != population["policy"]
                        or record.get("candidate_ids_sha256") != population["candidate_ids_sha256"]):
                    raise ValueError("Existing evaluation uses a different or unknown evaluator/population; choose a new --out file.")
    spec_path = out.with_name(out.name + ".spec.json")
    spec_path.write_text(json.dumps(
        {**spec.as_dict(), "_metrics": s, "_top_k": top_k, "_pass_at": a.pass_at,
         "_evaluator_version": EVALUATOR_VERSION,
         "_candidate_population": population,
         # 🔴 **실제로 쓴 구성 전체** (P0-2 2b) — recipe id · 내용 해시 · resolved 해시 ·
         # recipe 와 다르게 돈 축(overrides) · runtime. 이 한 칸으로 런을 다시 만든다
         "_resolved": resolved.to_artifact(),
         # 🔴 **split 이 사이드카에 없으면 dev 런과 heldout 런을 나중에 못 가린다** —
         # 시험지가 다른 두 점수를 같은 기준선에 대고 재는 사고(D-052)의 재발 경로다
         "_split": split.value, "_unlock_reason": a.unlock_reason or None,
         "_min_status": a.min_status, "_cases": len(run.cases),
         # 🔴 **골든셋 판을 디스크에 남긴다** (RUNBOOK §6) `[실측 2026-09-17]`.
         # P-028 이 `RunResult` 에 판을 실었는데 **디스크에 남는 것에는 없었다** —
         # 고리가 절반만 닫혀 있었다. 게이트가 *"`runs/*.jsonl` 의 golden_version"* 을
         # 재라는데 **잴 것이 없었다.** 메모리에만 있는 판은 없는 판이다.
         # ▲ `_golden_path` 도 남긴다 — 판이 같아도 **다른 파일**일 수 있다
         "_golden_path": str(a.golden), "_golden_version": run.golden_version,
         "_golden_hash": run.golden_hash, "_allowances": list(run.allowances)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with out.open("a", encoding="utf-8") as f:
        for c in run.cases:
            f.write(c.model_dump_json() + "\n")
    # --out 에 상대경로가 오면 relative_to 가 터진다. 표시용이라 실패해도 런을 죽이지 않는다
    try:
        shown = out.resolve().relative_to(ROOT)
    except ValueError:
        shown = out
    print(f"\n  → case 단위 결과 append: {shown} ({len(run.cases)}행)")


if __name__ == "__main__":
    main()
