"""R2 — 청크를 벡터로. **검색은 아직 안 한다.**

산출물:
    index/<run>/embeddings.npy          (N, 1024) float32
    index/<run>/embedding_results.jsonl  행 ↔ chunk_id ↔ input_hash ↔ 모델 출처
    index/<run>/sparse_weights.jsonl     `--sparse` 일 때만. 행 순서가 위와 같다
    index/<run>/index_accounting.json    🔴 **회계** — 표현 → 판정 → candidate → backend (P0-1)

```
./run.sh embed <문서> --recipe mgmt-slides-v1                       # recipe 의 index_run 으로
./run.sh embed <문서> --recipe mgmt-slides-v1 --index-run R4-rv2    # 새 접두어로 다시 빌드
./run.sh embed <문서> --recipe <id> --plan-only                     # 회계만
```

🔴 **구성은 recipe 하나에서 온다** (P0-2 2e). 전엔 청커 축·모델을 env(`RAGKIT_*`)에서,
prefix·normalization 은 이 파일 리터럴에서, 한도는 `EMBED_MAX_CHARS=2048` 상수에서,
색인 이름은 위치 인자(없으면 **`R2`**)에서 받았다 — 설정 통로가 넷이었다. 이제
`ResolvedRecipe` 가 전부 주고, **`provenance.json` 에 그 구성과 해시를 통째로 남긴다.**

🔴 **sparse 는 `flag:` 어댑터에서만 된다** — bge-m3 의 learned sparse 를 내는 것은
FlagEmbedding 뿐이다. recipe `embedding.representations` 에 `sparse` 를 넣는다.
▲ **캐시를 강제로 끈다** — 캐시는 dense 만 담아서 sparse 를 조용히 잃는다.

**게이트를 통과 못 하면 저장하지 않는다** — 223개를 남기면 그 사실을 아무도 모른다.

🔴 **P0-1 — 색인 입력은 `IndexCandidate` 뿐이다** `[2026-09-28]`.
앞 판은 `Chunk` 를 **직접** 받아 `MemoryDenseIndex.plan()` 의 `len>max_chars` **한 줄만** 보고
색인했다. `DescriptionEnricher`·`RulesEligibility` 는 있었는데 **이 경로가 안 불렀다.**
⇒ 지금은 `Chunk → raw 표현 → 적격성 → IndexCandidate → backend 판정 → 임베딩` 이고,
**`Chunk` 를 직접 받는 우회 경로가 없다** (P-061).

▲ **`--plan-only`** — 임베딩 전에 회계만 찍고 멈춘다. 카디널리티가 안 맞으면
검색 평가로 넘어가지 않기 위해서다.

🔴 **import 해도 아무 일도 일어나지 않는다** `[2026-09-28]` — 앞 판은 247줄 전부가
모듈 최상위에서 실행돼서(backlog C-1) *"import 가 곧 색인"* 이었다. 테스트도 못 붙였다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document                            # noqa: E402
from chunk_probe import probe                                   # noqa: E402

from rag.embedders import (CachedEmbedder, EmbedderError,   # noqa: E402
                           VectorCache)
from rag.indexes.artifact import FORMAT, stage_artifact
from rag.indexes import MemoryDenseIndex                    # noqa: E402
from rag.representations import (RulesEligibility, build_candidates,   # noqa: E402
                                 raw_representation)
from rag.schema.index_candidate import BackendOutcome         # noqa: E402
from rag.schema.representation import EligibilityOutcome      # noqa: E402
from rag.context.citation import format_location                    # noqa: E402  위치 표시는 렌더러 한 곳 (P-064 ⑦)
from wiring import build_embedder, pop_sparse, resolve_recipe   # noqa: E402

# 🔴 **임베딩 한도는 recipe `index.max_chars` 다** (P0-2 2e — 전엔 `EMBED_MAX_CHARS = 2048` 상수).
# 컷을 **자**로 잡는 이유: 토큰은 실측 자/토큰이 1.25~2.98 로 흔들려 사전 판정에 못 쓴다.
# 관측 최솟값 1.25 를 쓰면 2,048자 ≤ 1,638토큰 < 2,048 한도라 **절대 안 넘는다**.
# `[실측 2026-09-15]` 5판본 1,911청크 중 13건(0.7%)이 걸린다 — figure 4 · prose 9 · **table 0**.
# 🔴 **이것은 적격성이 아니라 backend 수용 판정이다** (P-061) — `BackendPlanDecision` 이 든다
#: 결과를 안 바꾸는 값 — runtime 이다. 해시에 안 들어간다
EMBED_BATCH_SIZE = 16


def snapshot_gate(argv: list[str]) -> None:
    """🔴 층 0 관문 — **색인을 만들기 전에 코퍼스를 대조한다** (RUNBOOK §0).

    **왜 여기인가.** 파싱본·청크는 다시 만들 수 있지만 **색인은 "이 코퍼스에서 나왔다" 를
    주장하는 산출물**이다. 코퍼스가 바뀐 뒤 만든 색인은 그 주장이 거짓이고, 거짓인 줄
    모른 채 §8 이후를 전부 잰다.
    **왜 자동인가.** §0 이 막으려는 것은 *"코퍼스가 조용히 바뀌는 것"* 인데, 그 변화를
    사람이 알아채서 검사를 돌릴 수 있었다면 **애초에 조용하지 않았다.**
    ▲ **스냅샷이 없으면 막지 않는다** — 층 0 을 안 세운 코퍼스도 돌아야 한다.
       다만 그 사실은 `provenance.json` 에 `null` 로 남아 "안 쟀다" 를 말한다
    """
    snap_file = ROOT / "corpus" / "snapshot.json"
    docs_dir = ROOT / "corpus" / "docs"
    if not (snap_file.is_file() and docs_dir.is_dir()):
        return
    from rag.snapshot import verify as verify_snapshot
    vr = verify_snapshot(docs_dir, snap_file)
    if vr.ok:
        return
    print(f"\n🔴 **코퍼스가 스냅샷과 다르다** — {vr.reason()}", file=sys.stderr)
    print("   이 상태로 만든 색인은 **어느 코퍼스의 것인지 말할 수 없다.**", file=sys.stderr)
    print("   · 코퍼스가 바뀐 게 맞으면 `./run.sh snapshot create --corpus-version <새 판>`",
          file=sys.stderr)
    print("   · 그래도 만들려면 `--ignore-snapshot` (권하지 않는다)", file=sys.stderr)
    if "--ignore-snapshot" not in argv:
        sys.exit(2)
    print("   ▲ --ignore-snapshot — **불일치를 알고 진행한다**", file=sys.stderr)


def candidates_for(doc: str, resolved, *, eligibility_config: dict[str, Any] | None = None):
    """문서 → `IndexCandidate[]`. **색인 입력을 만드는 유일한 경로다.**

    🔴 청킹 경로를 복제하지 않는다 — 조립 정본은 `rag/chunkers/build.py` 다
    (`runpy` 를 걷어냈다 · 09-21 audit C1).

    Phase 1 은 **기존 1:1 경로를 새 계약으로 감싸는 것**이다: 본문을 `kind=raw` 표현으로
    감싸고 적격성을 거친다. 🔴 **본문을 특례로 두지 않는 이유가 그것이다** — 특례를 남기면
    *"표현을 거치지 않는 경로"* 가 살아 있고, 그게 지금 고치는 결함이다.
    """
    chunks = list(probe(doc, chunk_args=resolved.chunk_args())[0].chunks)
    reps = [raw_representation(c) for c in chunks]
    verdicts = RulesEligibility().judge(chunks, reps, eligibility_config or {})
    # 🔴 표현 판정만 쓴다 — `representation_id is None` 은 **청크 본문 판정**이라
    # 표현 판정으로 쓰면 회계가 이중으로 센다 (`build_candidates` 가 가른다)
    candidates, counts = build_candidates(reps, verdicts)
    return chunks, candidates, counts


def accounting(counts: dict[str, int], decisions, indexed: int | None = None) -> dict[str, Any]:
    """회계 보고서. 🔴 **stdout 만으로 남기지 않는다** — baseline seal·회귀에서 바로 비교한다."""
    back: dict[str, int] = {o.value: 0 for o in BackendOutcome}
    for d in decisions:
        back[d.outcome.value] += 1
    return {
        "representation_count": counts["representations"],
        "eligibility": {o.value: counts[o.value] for o in EligibilityOutcome},
        "candidate_count": counts["candidates"],
        "backend": back,
        "indexed_count": indexed,
    }


def print_accounting(acct: dict[str, Any]) -> bool:
    """회계식을 화면에 찍고 **성립 여부**를 돌려준다 (설계 §13).

    🔴 **수가 안 맞으면 검색 평가로 넘어가지 않는다.** 분모가 어디서 줄었는지 못 대는
    상태로 지표를 읽으면 그 지표가 무엇의 비율인지 알 수 없다.
    """
    e, b = acct["eligibility"], acct["backend"]
    n, a, c = acct["representation_count"], sum(e.values()), acct["candidate_count"]
    print("  ── 회계 (P0-1) ──")
    print(f"  표현            {n}")
    for k, v in e.items():
        print(f"    {k:<20} {v}")
    print(f"  IndexCandidate  {c}")
    for k, v in b.items():
        print(f"    {k:<20} {v}")
    if acct["indexed_count"] is not None:
        print(f"  실제 indexed    {acct['indexed_count']}")
    ok = True
    for label, got, want in (
            ("N = A+B+C+D", a, n),
            ("INDEXABLE = candidate", e[EligibilityOutcome.INDEXABLE.value], c),
            ("candidate = accepted+rejected+error", sum(b.values()), c),
    ):
        hit = got == want
        ok &= hit
        print(f"  {'●' if hit else '🔴'} {label:<36} {got} {'==' if hit else '!='} {want}")
    if acct["indexed_count"] is not None:
        hit = b[BackendOutcome.ACCEPTED.value] == acct["indexed_count"]
        ok &= hit
        print(f"  {'●' if hit else '🔴'} {'accepted = indexed':<36} "
              f"{b[BackendOutcome.ACCEPTED.value]} {'==' if hit else '!='} {acct['indexed_count']}")
    return bool(ok)


def dimension_mismatch(results: list, V: np.ndarray, config: dict[str, Any]) -> int:
    """차원 게이트 — **특정 모델의 차원을 박지 않는다** (F02 · 전엔 `!= 1024` 였다).

    기대 차원은 두 곳에서만 온다: ① 요청한 절단 차원 `config["dimension"]`(있을 때)
    ② 없으면 결과가 **스스로 선언한** `EmbeddingResult.dimension`. 행렬 `V` 와 대조한다.
    어긋난 결과 수를 돌려준다 — 행렬이 2차원이 아니면 전부 어긋난 것으로 센다.
    """
    if V.ndim != 2:
        return len(results) or 1                  # 빈 결과도 "0 = 통과" 로 새지 않게 한다
    got = V.shape[1]
    want = config.get("dimension")
    bad = sum(1 for r in results if r.dimension != got)          # 선언 ≠ 실물
    if want and int(want) != got:
        bad += V.shape[0]                                          # 요청 ≠ 실물
    return bad


def run_embedding_pipeline(candidates: list, *, resolved, doc: str,
                           config: dict[str, Any], flags: dict[str, bool],
                           chunks_by_id: dict[str, Any],
                           counts: dict[str, int]) -> int:
    """🔴 **경계가 `IndexCandidate[]` 다.** `Chunk` 를 직접 받는 우회 경로가 없다 (P-061).

    `chunks_by_id` 는 **보고용**이다 — `excluded.jsonl` 의 `lane`·`page` 를 앞 판과 같은
    모양으로 남기기 위해서다. **판정에 쓰지 않는다.**
    """
    run, max_chars = resolved.index_run, resolved.index.max_chars
    want_sparse = "sparse" in config["representations"]
    index = MemoryDenseIndex()
    accepted, decisions = index.plan_candidates(candidates, max_chars=max_chars)
    rejected = [d for d in decisions
                if d.outcome is BackendOutcome.REJECTED_BY_BACKEND]

    reps_label = "+".join(config["representations"])
    print(f"■ {run} · {doc} · {resolved.pipeline.embed_model} · candidate {len(accepted)}개 → {reps_label} 임베딩")
    if rejected:
        print(f"  ▲ **backend 가 거부** {len(rejected)}건 (>{max_chars}자) — "
              "🔴 **적격성 제외가 아니다** (P-061). 목록은 excluded.jsonl 에 남긴다")
        for d in rejected[:5]:
            cid = d.detail.get("chunk_id", "?")
            ch = chunks_by_id.get(cid)
            lane = ch.lane.value if ch is not None else "?"
            where = (format_location(ch.span.unit, ch.span.page_start, ch.span.page_end, ch.span.external_ref)
                     if ch is not None else "-")
            print(f"     [{lane:6}] {where:<6} {d.detail.get('chars', 0):>6}자  {cid}")
        if len(rejected) > 5:
            print(f"     … 외 {len(rejected)-5}건")
    print(f"  설정: {config}\n")

    acct = accounting(counts, decisions)
    if not print_accounting(acct):
        print("\n🔴 **회계가 안 맞는다 — 임베딩하지 않는다.** 분모가 어디서 줄었는지 먼저 댄다")
        return 2
    print()
    if flags["plan_only"]:
        print("  ▲ --plan-only — **임베딩 전에 멈춘다.** 회계만 확인했다")
        return 0
    if not accepted:
        print("🔴 FAIL — backend 가 받은 후보가 0 이다. 임베딩하지 않는다 — 위 회계에서 어디서 0 이 됐는지 본다")
        return 1

    # 🔴 어댑터 선택도 **배선 정본**이 한다 (D-051) — 이름에 `/` 가 있으면 HF
    emb = build_embedder(resolved.pipeline)
    # 🔴 **캐시는 없어도 되는 것이다** — 끄면 그냥 매번 호출한다. `--no-cache` 로 끈다.
    # 키에 모델·설정·정밀도가 다 들어가므로(D-014 ②) 설정을 바꾸면 자동으로 미스가 난다
    cache = None
    if want_sparse:
        # 🔴 sparse 를 만들 때는 캐시를 **끈다** — `CachedEmbedder` 가 거부한다
        print("  ▲ **캐시를 끈다** — 캐시는 dense 만 담아 sparse 를 잃는다 (cached.py 가 거부한다)")
    elif not flags["no_cache"]:
        cache = VectorCache(ROOT / "runs" / "cache" / "embeddings")
        emb = CachedEmbedder(emb, cache)
    try:
        results, vectors = emb.embed(accepted, config)
    except EmbedderError as e:
        print(f"🔴 FAIL — {e}")
        print("  **일부만 저장하지 않는다.** 원인을 고치고 다시 돌린다")
        return 1

    V = np.asarray(vectors, dtype=np.float32)
    # 🔴 빈 결과는 게이트 **전에** 선다 (리뷰 · 2026-09-30) — 전엔 `norm(axis=1)` 이 AxisError 로 터졌다
    if not accepted or not results or V.ndim != 2 or V.shape[0] == 0:
        print(f"🔴 FAIL — 색인할 것이 없다: 후보 {len(accepted)} · 결과 {len(results)} · 행렬 {V.shape}")
        print("  위 회계에서 **어디서 0 이 됐는지** 본다 — 적격성 탈락인가, backend 거부(max_chars)인가")
        return 1
    # 🔴 **어댑터 내부를 직접 보지 않는다** — 배선이 흡수한다 (D-051)
    sparse = pop_sparse(emb) if want_sparse else None

    # ── 게이트 ──────────────────────────────────────────────────────────
    norms = np.linalg.norm(V, axis=1)
    ids = {c.chunk_id for c in accepted}
    checks = [
        ("입력 candidate",       len(accepted),                       len(accepted)),
        ("임베딩 결과",          len(results),                        len(accepted)),
        ("중복 chunk_id",        len(results) - len({r.chunk_id for r in results}), 0),
        ("누락",                 len(ids - {r.chunk_id for r in results}), 0),
        ("차원 어긋남",          dimension_mismatch(results, V, config), 0),
        ("NaN",                  int(np.isnan(V).sum()),              0),
        ("Inf",                  int(np.isinf(V).sum()),              0),
        ("0 벡터",               int((norms == 0).sum()),             0),
        ("input_hash 누락",      sum(1 for r in results if not r.input_hash), 0),
        ("model_digest 불일치",  len({r.model_digest for r in results}) - 1, 0),
    ]
    if want_sparse:
        # 🔴 **"만들었다" 와 "쓸 수 있다" 는 다르다.** 전부 빈 weights 면 파일은 생기고
        # 검색은 0점만 낸다 — dense 의 "0 벡터" 와 같은 증상이고 HTTP 200 처럼 조용하다
        n_sp = len(sparse or [])
        empty = sum(1 for w in (sparse or []) if not w)
        checks += [
            ("sparse 개수",        n_sp,                                   len(accepted)),
            ("sparse 빈 weights",  empty,                                  0),
            ("extra_refs 누락",    sum(1 for r in results if "sparse" not in r.extra_refs), 0),
        ]
    print("  ── 게이트 ──")
    ok = True
    for name, got, want in checks:
        hit = got == want
        ok &= hit
        print(f"  {'●' if hit else '🔴'} {name:<18} {got}" + ("" if hit else f"  (기대 {want})"))

    print(f"\n  L2 norm  min {norms.min():.6f} · 중앙 {np.median(norms):.6f} · max {norms.max():.6f}")
    print("           ▲ **기록만 한다 — 다시 정규화하지 않는다**")
    print(f"  모델     {results[0].model_id} · digest {str(results[0].model_digest)[:20]}")
    print(f"  벡터     shape {V.shape} · dtype {V.dtype}")

    if not ok:
        print("\n🔴 게이트 실패 — 저장하지 않는다")
        return 1

    return _save(V, results, sparse, decisions, chunks_by_id, counts,
                 resolved=resolved, doc=doc, cache=cache)


def _save(V, results, sparse, decisions, chunks_by_id, counts, *,
          resolved, doc: str, cache) -> int:
    """artifact 저장. **게이트를 통과한 뒤에만 부른다.**"""
    run = resolved.index_run
    out = ROOT / "index" / f"{run}-{doc}"
    require_sparse = "sparse" in resolved.embedding.representations
    if sparse is not None and len(sparse) != len(results):
        raise ValueError("sparse row count disagrees with embedding results")
    with stage_artifact(out, require_sparse=require_sparse) as staging:
        _write_artifact(staging, V, results, sparse, decisions, chunks_by_id, counts,
                        resolved=resolved, doc=doc)
    if cache is not None:
        print("\n" + cache.report())
    print(f"\n  ✅ 저장 — {out.relative_to(ROOT)} ({len(results)} rows; sealed)")
    return 0


def _write_artifact(out, V, results, sparse, decisions, chunks_by_id, counts, *,
                    resolved, doc):
    run = resolved.index_run
    np.save(out / "embeddings.npy", V)
    with (out / "embedding_results.jsonl").open("w") as f:
        for i, r in enumerate(results):
            d = r.model_dump()
            # 🔴 **`vector_ref` 를 이 런 기준으로 다시 쓴다.** 캐시에서 복원한 결과는
            # **옛 런의 참조**를 달고 온다 — 그대로 두면 artifact 가 거짓말을 한다
            d["vector_ref"] = f"npy://embeddings.npy#{i}"
            # 🔴 `extra_refs` 도 **같은 이유로** 다시 쓴다
            if d.get("extra_refs", {}).get("sparse"):
                d["extra_refs"] = {**d["extra_refs"],
                                   "sparse": f"jsonl://sparse_weights.jsonl#{i}"}
            f.write(json.dumps({"row_index": i, **d}, ensure_ascii=False) + "\n")

    if sparse is not None:
        # 🔴 **행 순서가 계약이다** — `embeddings.npy` 의 `#i` 와 같은 i 여야 한다
        with (out / "sparse_weights.jsonl").open("w") as f:
            for i, (r, w) in enumerate(zip(results, sparse)):
                f.write(json.dumps({"row_index": i, "chunk_id": r.chunk_id,
                                    "weights": {str(k): float(v) for k, v in w.items()}},
                                   ensure_ascii=False) + "\n")

    # 🔴 **파일은 처분의 직렬화다** — 정본은 `BackendPlanDecision` 이다.
    # ▲ 형식은 앞 판과 **같게 유지한다** — `eval_run` 이 이 파일을 직접 읽는다.
    # 이름을 바꾸는 것은 다음 단계다 (한 작업에 두 이전을 섞지 않는다)
    rejected = [d for d in decisions if d.outcome is BackendOutcome.REJECTED_BY_BACKEND]
    with (out / "excluded.jsonl").open("w") as f:
        for d in rejected:
            cid = d.detail.get("chunk_id", "")
            ch = chunks_by_id.get(cid)
            f.write(json.dumps(
                {"chunk_id": cid,
                 "lane": ch.lane.value if ch is not None else None,
                 "page": ch.span.page_start if ch is not None else None,
                 "chars": d.detail.get("chars"),
                 "reason": d.reason, "preview": d.detail.get("preview", ""),
                 # 🔴 **새로 남기는 것** — 이게 적격성 제외가 아니라 backend 거부라는 사실
                 "outcome": d.outcome.value, "backend_id": d.backend_id},
                ensure_ascii=False) + "\n")

    # 🔴 **회계를 artifact 로 남긴다** (P0-1) — stdout 만으로는 baseline seal·회귀에서 못 쓴다
    acct = accounting(counts, decisions, indexed=len(results))
    (out / "index_accounting.json").write_text(
        json.dumps(acct, ensure_ascii=False, indent=2), encoding="utf-8")

    # 🔴 **이 색인이 어느 코퍼스에서 나왔나** — RUNBOOK §0 게이트.
    # 골든셋 판과 같은 계열이다: 골든셋이 같아도 **코퍼스가 바뀌면 비교가 무효**다.
    # 스냅샷이 없으면 `null` 로 남긴다 — **없다는 사실이 기록돼야** "안 쟀다" 를 가른다
    snap_path = ROOT / "corpus" / "snapshot.json"
    prov = {"index_run": run, "document_id": doc,
            "source_snapshot_id": None, "corpus_version": None,
            "note": "corpus/snapshot.json 이 없다 — 층 0 을 안 세웠다"}
    if snap_path.is_file():
        sn = json.loads(snap_path.read_text(encoding="utf-8"))
        prov = {"index_run": run, "document_id": doc,
                "source_snapshot_id": sn["source_snapshot_id"],
                "corpus_version": sn["corpus_version"],
                "sensitivity": sn["governance"]["sensitivity"],
                "external_llm_allowed": sn["governance"]["external_llm_allowed"]}
    # 🔴 **이 색인을 만든 구성 전체** (P0-2 2e) — 전엔 청커 축·모델·prefix·한도가 어디에도
    # 없어서 *"이 색인이 어떤 구성으로 만들어졌나"* 를 청크를 재생성해 input_hash 로 **역추적**
    # 해야 했다(2b). 이제 설정 수준 출처(resolved_hash)와 내용 수준 대조(input_hash)가 둘 다 있다
    prov["artifact_format"] = FORMAT
    prov["build"] = resolved.to_artifact()
    (out / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2),
                                         encoding="utf-8")



def main(argv: list[str] | None = None) -> int:
    """CLI. 🔴 **인자 해석을 먼저 하고 그 뒤에 아무것도 argv 를 덮지 않는다.**

    `[실측 2026-09-16]` 앞 판은 `chunk_probe` 가 `sys.argv` 를 덮어써서 **그 뒤 플래그 검사가
    영영 안 걸렸다** — `--no-cache` 가 그 이유로 죽어 있었다.
    """
    import argparse
    ap = argparse.ArgumentParser(description="청크 → IndexCandidate → 벡터 (색인 빌드)")
    ap.add_argument("doc", nargs="?", default=None,
                    help="문서(파싱본 이름). 없으면 코퍼스의 첫 문서 (P-023)")
    ap.add_argument("--recipe", required=True, help="recipe id 또는 경로 — 빌드 구성 전부")
    ap.add_argument("--index-run", default=None, help="색인 접두어 override. 🔴 frozen 접두어는 덮지 않는다")
    # 빌드 축 override — 스윕이 청커·모델을 바꿀 때 쓴다(eval_run 과 같은 이름)
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--table-chunker", default=None, choices=["block", "record", "both"])
    ap.add_argument("--repeat-header", default=None, choices=["on", "off"])
    ap.add_argument("--representations", default=None,
                    help="쉼표 구분 override. 예: dense,sparse (sparse 는 flag: 모델만)")
    # 아래는 **runtime** — 결과(벡터)를 안 바꾼다
    ap.add_argument("--plan-only", action="store_true", help="회계만 찍고 임베딩 전에 멈춘다")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--ignore-snapshot", action="store_true")
    a = ap.parse_args((sys.argv if argv is None else argv)[1:])
    doc = a.doc or default_document()

    reps = [x.strip() for x in a.representations.split(",")] if a.representations else None
    resolved = resolve_recipe(a.recipe, runner="embed", overrides={
        "index_run": a.index_run, "embedding.representations": reps,
        "embed_model": a.embed_model, "table_chunker": a.table_chunker,
        "repeat_header": a.repeat_header},
        runtime={"doc": doc, "batch_size": EMBED_BATCH_SIZE, "no_cache": a.no_cache,
                 "plan_only": a.plan_only})

    # 🔴 **frozen 기준선을 덮지 않는다** — 그 접두어·문서의 artifact 가 이미 있으면 선다.
    # 다시 빌드하려면 새 접두어(`--index-run`)로 만들고 대조한다
    out = ROOT / "index" / f"{resolved.index_run}-{doc}"
    if (out.exists() or out.is_symlink()) and not a.plan_only:
        print(f"🔴 {out.relative_to(ROOT)} 가 이미 있다 — 덮어쓰지 않는다. "
              f"새 접두어를 `--index-run` 으로 준다", file=sys.stderr)
        return 2

    snapshot_gate(["--ignore-snapshot"] if a.ignore_snapshot else [])

    config = resolved.embed_config(batch_size=EMBED_BATCH_SIZE)
    chunks, candidates, counts = candidates_for(doc, resolved)
    return run_embedding_pipeline(
        candidates, resolved=resolved, doc=doc, config=config,
        flags={"plan_only": a.plan_only, "no_cache": a.no_cache},
        chunks_by_id={c.chunk_id: c for c in chunks}, counts=counts)


if __name__ == "__main__":
    raise SystemExit(main())
