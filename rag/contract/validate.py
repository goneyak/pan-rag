"""`--dry-run` — 경로·해시·모델을 대조까지만 하고 **호출 없이 끝낸다.**

CLAUDE.md 실험규칙 6:
  - 하네스는 인자 없이 부르면 멈춘다. 기본값으로 실전 런에 들어가면 안 된다.
  - `--dry-run` 을 반드시 둔다. 확인할 방법이 실전 런밖에 없으면 사고는 반복된다.

이 단계에서 잡아야 하는 것 — 코퍼스 파일이 없다 · 해시가 바뀌었다 ·
**Spec 의 느슨한 모델 이름이 무엇으로 해결되는가**(D-006). 색인 3시간을 태운 뒤에
알면 안 되는 것들이다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from rag.guards.transport import EgressDenied, open_local
from datetime import datetime
from pathlib import Path

import rag
from rag import registry
from rag.contract.experiment import ExperimentSpec, load_spec
from rag.contract.manifest import RunManifest, RunStatus

# 🔴 **자기 깊이를 세지 않는다** (P-006). 정본은 `rag.paths` 하나다 —
# 여기가 마지막 잔재였고, 주석엔 앞 프로젝트 이름(`rag-kit`)까지 남아 있었다.
# `test_paths.py` 가 **`runners/` 만 보고 있어서** 못 잡았다 `[실측 2026-09-17]`
from rag.paths import PROJECT_ROOT  # noqa: E402


def _sha256(path: Path) -> str:
    """파일 해시. 큰 PDF 가 있으므로 스트리밍으로 읽는다 (50MB 코퍼스)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def _git(*args: str) -> str | None:
    """git 호출. 저장소 밖이거나 git 이 없으면 None — 그것도 기록할 사실이다."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# ── 임베딩 런타임 한도 탐침 (D-021) ──────────────────────────────────────
#: 탐침용 한국어 단위 문장. 실측 자/토큰이 1.4~3.0 으로 흔들리므로 **정확할 필요가 없다** —
#: 이분 탐색이 경계를 정확히 잡는다. 여기 값은 시작점일 뿐이다
_PROBE_UNIT = "경제성장률 전망치는 다음과 같다. "


def _embed_ok(endpoint: str, model: str, text: str) -> tuple[bool, int | None]:
    """`truncate=false` 로 넣어본다. **이게 판정자다** (D-021 ③).

    `prompt_eval_count == limit` 로 추론하지 않는다 — 서버가 이미 답을 알고 있다.
    """
    body = json.dumps({"model": model, "input": text, "truncate": False}).encode()
    req = urllib.request.Request(f"{endpoint.rstrip('/')}/api/embed", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with open_local(req, timeout=120) as r:
            return True, json.loads(r.read()).get("prompt_eval_count")
    except urllib.error.HTTPError:
        return False, None
    except EgressDenied:
        raise
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False, None


def _probe_embedding_limit(endpoint: str, model: str, declared: int | None
                           ) -> tuple[int | None, bool]:
    """이 런타임이 실제로 받는 최대 토큰 수. 반환: (실측값, 선언값이 맞았나)

    **선언값을 먼저 시험한다** — 맞으면 한 번으로 끝난다. 틀리면 이분 탐색으로 내려간다.
    bge-m3 가 실제로 그 경우였다 — `/api/tags` 는 8192, 실제는 **2048**(D-021 ①).
    """
    if not declared:
        declared = 8192                     # 시작점일 뿐. 실패하면 탐색이 내려간다
    # 선언값을 살짝 넘겨 본다 — 통과하면 선언값은 안전하다
    reps = max(1, int(declared * 1.6 / len(_PROBE_UNIT)) + 1)
    ok, _ = _embed_ok(endpoint, model, _PROBE_UNIT * reps)
    if ok:
        return declared, True               # 선언값 이상이 들어갔다

    lo, hi, best = 1, reps, None
    while lo <= hi:                          # 경계를 정확히 잡는다 (~11회)
        mid = (lo + hi) // 2
        ok, cnt = _embed_ok(endpoint, model, _PROBE_UNIT * mid)
        if ok:
            best, lo = cnt, mid + 1
        else:
            hi = mid - 1
    # ▲ **탐침 해상도가 있다** — 단위 문장이 ~9토큰이라 경계를 그 단위로만 짚는다.
    # 실제 한도 2048 에 대해 2045 가 나온다. 그 차이를 "선언값이 틀렸다" 로 읽으면 오탐이다
    slack = _estimate_unit_tokens()
    return best, (best is not None and declared is not None and best + slack >= declared)


def _estimate_unit_tokens() -> int:
    """탐침 단위 문장의 대략 토큰 수. 해상도 여유로 쓴다."""
    return max(1, round(len(_PROBE_UNIT) / 1.79))   # 1.79 = 이 코퍼스 실측 중앙값


#: 🔴 **실증된 나쁜 순서.** `(먼저, 나중)` 이 이 순서로 오면 막는다.
#: 일반 규칙을 만들지 않는다 — 실측된 것 하나만 (D-020 의 "v1 은 좁게" 와 같은 태도)
_REFINER_ORDER_CONFLICT = {
    ("overlap", "adjacent_merge"):
        "overlap 이 앞 청크 꼬리를 붙인 뒤 adjacent_merge 가 같은 파편을 또 붙여 "
        "**내용이 중복된다**(실증 2026-09-14). 순서를 adjacent_merge → overlap 으로 둔다",
}


def _bad_refiner_order(spec) -> list[str]:
    """정제 순서가 알려진 충돌을 만드는지. **순서가 결과를 바꾼다** (D-020)."""
    ids = [r.id for r in spec.refiner]
    out = []
    for (first, second), why in _REFINER_ORDER_CONFLICT.items():
        if first in ids and second in ids and ids.index(first) < ids.index(second):
            out.append(f"정제 순서 충돌: {first} → {second} — {why}")
    return out


def _embedding_capability_problems(spec, verbose: bool = False) -> list[str]:
    """런타임이 낼 수 있는 표현인가 · 모델 정책과 Spec 이 어긋나지 않나.

    **문서가 아니라 여기서 막는다** — `embedding-survey.md` 에 제약 그래프를 그려도
    Spec 은 안 읽는다. `Ollama + colbert` 를 선언하면 **런타임에 가서야 터진다.**
    """
    from rag.embedders.capability import Representation, policy_for

    out: list[str] = []
    emb = spec.embedding
    want = [r.strip() for r in (emb.representations or ["dense"])]

    # ① 런타임 능력
    cap = None
    impl = registry.available("embedder")["embedder"]
    if emb.provider in impl:
        cls = registry.get("embedder", emb.provider)
        cap = cls.capability()
        if cap.unavailable_reason:
            # **"미구현" 과 "설치 안 됨" 은 다르다** — 사유를 그대로 보여준다
            out.append(f"런타임 '{emb.provider}' 을 쓸 수 없다 — {cap.unavailable_reason}")
        can = {r.value for r in cap.representations}
        missing = [w for w in want if w not in can]
        if missing:
            out.append(
                f"런타임 '{emb.provider}' 은 {missing} 를 못 낸다 "
                f"(낼 수 있는 것: {sorted(can)}) — 런타임을 바꾸거나 표현을 줄인다")
    elif emb.provider not in ("databricks", "local"):
        out.append(f"임베더 미구현: {emb.provider}")

    # ② 모델 정책 — 🔴 **prefix 는 모델마다 반대다**
    pol = policy_for(emb.model)
    if pol is not None:
        # 🔴 **원문이 밖으로 나간다** (D-016) — 고객사 문서에는 별도 승인이 필요하다
        if pol.hosting.value == "api":
            out.append(
                f"'{pol.model_key}' 는 **외부 API** 다 — 원문이 밖으로 나간다. "
                f"지금 코퍼스는 공개자료지만 **고객사 문서에는 그 조직의 승인이 "
                f"별도로 필요하다**(D-016). 의식적으로 켠 게 맞나")
        # 🔴 시각 문서 모델은 입력이 `Chunk.content` 가 아니라 **페이지 이미지**다
        if pol.modality.value == "visual":
            out.append(
                f"'{pol.model_key}' 는 **시각 문서 모델**이다 — 입력이 페이지 이미지라 "
                f"파싱·청킹을 통째로 우회한다. 지금 계약(Chunk.content → 벡터)과 안 맞는다")
    if pol is None:
        if verbose:
            print(f"    ▲ 모델 정책 미상: '{emb.model}' — prefix 를 안 붙이는 것이"
                  f" 맞는지 **확인 안 됐다**")
    else:
        if pol.prefix_required and not (emb.document_prefix or emb.query_prefix):
            out.append(
                f"'{pol.model_key}' 는 prefix 가 **필수**인데 Spec 이 비어 있다 — "
                f"권장 doc={pol.document_prefix!r} query={pol.query_prefix!r}. "
                f"한쪽만 붙이거나 안 붙이면 검색이 조용히 나빠진다 (D-023)")
        if not pol.prefix_required and (emb.document_prefix or emb.query_prefix):
            out.append(
                f"'{pol.model_key}' 는 prefix 가 불필요한데 Spec 이 붙이고 있다 — "
                f"{pol.notes}")
        if "ko" not in pol.languages and "multi" not in pol.languages:
            out.append(f"'{pol.model_key}' 는 언어가 {pol.languages} 다 — "
                       f"이 코퍼스는 한국어다")
        for w in want:
            if w not in {r.value for r in pol.native_representations}:
                out.append(f"'{pol.model_key}' 는 {w} 표현을 원래 안 낸다")
        if verbose:
            st = pol.policy_status.value
            mark = "실측" if st == "measured" else ("모델카드" if st == "documented" else "🔴 미검증")
            print(f"    · 모델 정책   {pol.model_key} · 언어 {pol.languages}"
                  f" · prefix {'필수' if pol.prefix_required else '불필요'}"
                  f" · 표현 {[r.value for r in pol.native_representations]}")
            print(f"    · 정책 근거   **{mark}** ({st}) · {pol.hosting.value} · {pol.modality.value}"
                  + ("" if st == "measured" else
                     "   ← 우리 코퍼스에서 **안 재봤다**"))
    if verbose and cap is not None:
        print(f"    · 런타임 능력 {cap.runtime_id} → {[r.value for r in cap.representations]}"
              f"   (선언: {want})")
    return out


def _chunk_ceiling_over(spec, runtime_max: int | None) -> int | None:
    """선언된 청커 상한 중 런타임 한도를 넘는 최댓값. 없으면 None.

    ▲ **추정 토큰끼리 비교하는 게 아니다** — 청커 `max_tokens` 는 추정 단위이고
    런타임 한도는 실제 단위라 **단위가 다르다.** 그래도 비교하는 이유는
    추정이 한도를 이미 넘으면 실제로는 **확실히 넘기 때문**이다(추정 < 실제, D-021 ①).
    반대 방향(추정은 통과인데 실제로 넘는 것)은 여기서 못 잡는다 — 그건 게이트가 잡는다.
    """
    if not runtime_max:
        return None
    over = [int(v) for cs in spec.chunker.values()
            if (v := cs.params.get("max_tokens")) is not None and int(v) > runtime_max]
    return max(over) if over else None


def _resolve_ollama_model(endpoint: str, wanted: str) -> tuple[str | None, str | None, int | None]:
    """Ollama 에게 실제 태그·digest 를 물어본다.

    Spec 은 `bge-m3` 라고 느슨하게 써도 되지만, 여기서 **무엇으로 해결되는지 보여준다**.
    `bge-m3` 와 `bge-m3:latest` 가 Ollama 에서 다른 것이라 한 번 밟았다 (D-006).

    반환: (해결된 태그, digest, 차원) — 닿지 못하면 전부 None
    """
    try:
        with open_local(f"{endpoint.rstrip('/')}/api/tags", timeout=5) as r:
            models = json.loads(r.read()).get("models", [])
    except EgressDenied:
        raise
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None, None, None

    names = [m.get("name", "") for m in models]
    # 정확히 일치 → 태그 없이 준 이름의 접두 일치 순으로 찾는다
    hit = next((m for m in models if m.get("name") == wanted), None)
    if hit is None:
        cands = [m for m in models if m.get("name", "").split(":")[0] == wanted.split(":")[0]]
        hit = cands[0] if cands else None
    if hit is None:
        return None, None, None
    dim = (hit.get("details") or {}).get("embedding_length")
    return hit.get("name"), hit.get("digest"), dim


def dry_run(spec_path: Path, verbose: bool = True) -> tuple[RunManifest, list[str]]:
    """Spec 을 읽고 실행 **없이** 대조한다. (manifest, 문제 목록) 을 돌려준다."""
    started = datetime.now().astimezone()
    problems: list[str] = []

    # ★ 안 부르면 registry 가 비어 '전부 미구현' 으로 거짓 보고한다
    unavail = registry.load_builtins()
    for mod, why in unavail.items():
        problems.append(f"부품 적재 실패 {mod} — {why} (미구현이 아니라 **설치 안 됨**)")
    spec: ExperimentSpec = load_spec(spec_path)          # 스키마 위반은 여기서 터진다
    spec_hash = _sha256(spec_path)

    # ── 1. 코퍼스 파일이 실제로 있나 ────────────────────────────────────
    # 🔴 **`source/` 를 보고 있었다** `[실측 2026-09-17]` — 워크스페이스 5폴더 관례의 이름인데
    # **이 프로젝트는 그 관례를 뺐다**(CLAUDE.md). 원본은 `corpus/vendor/` 에 산다.
    # 그래서 검증기가 **항상 없는 폴더를 짚고 매번 problem 을 냈다** — 늘 틀리는 경고는
    # 사람을 그 출력 전체에서 눈 돌리게 만든다. 그게 관문이 죽는 방식이다.
    # ▲ `corpus/` 는 `.gitignore` 에 걸려 **갓 받은 배포본에는 아예 없다** —
    # "폴더가 없다" 와 "폴더는 있는데 비었다" 를 **가른다**
    src = PROJECT_ROOT / "corpus" / "vendor"
    found: dict[str, str] = {}
    exts = ("*.pdf", "*.json", "*.md", "*.docx", "*.pptx", "*.xlsx")
    # ▲ 확장자를 PDF 로 좁히지 않는다 — **문서 유형이 바뀌어도 도는 kit** 이 목표다
    vendor_files = sorted(f for ext in exts for f in src.glob(ext)) if src.is_dir() else []
    if not src.is_dir():
        problems.append(f"코퍼스 폴더가 없다 ({src}) — `corpus.example/` 를 복사해 만든다")
    elif not vendor_files:
        problems.append(f"{src} 가 비었다 — 원본을 넣는다")
    if verbose:
        where = "없음" if not src.is_dir() else f"{len(vendor_files)}개"
        print(f"\n[1] 코퍼스 — 선언 {len(spec.corpus.documents)}건 / corpus/vendor/ {where}")
    if src.is_dir() and len(vendor_files) != len(spec.corpus.documents):
        problems.append(
            f"선언 {len(spec.corpus.documents)}건 ≠ corpus/vendor/ {len(vendor_files)}개 — 매핑을 확인한다"
        )
    for p in vendor_files:
        h = _sha256(p)
        found[p.name] = h
        if verbose:
            print(f"    · {p.name[:52]:<52} {p.stat().st_size/1e6:6.1f}MB  {h[7:19]}")

    # ── 2. 파서 — 선언된 것이 registry 에 실제로 있나 ───────────────────
    # registry 가 "무엇이 있나" 의 정본이다. 여기서 하드코딩하면 정본이 둘이 된다
    have_parsers = set(registry.available("parser")["parser"])
    if verbose:
        print("\n[2] 파서 레인")
        for lane, ls in spec.parsers.lanes.items():
            marks = " → ".join(
                f"{p}{'' if p in have_parsers else '(미구현)'}" for p in ls.chain
            )
            print(f"    · {lane.value:<7} chain={marks}  실패시={ls.on_all_failed.value}")
        # ▲ 선택 정책은 **항상** 보여준다. 전에는 `missing_parsers` 블록 안에 있어서
        # **파서가 다 구현되면 오히려 안 보였다** `[실측 2026-09-17]`
        print("    선택 정책:")
        for et, prefs in spec.parsers.selection.by_element_type.items():
            print(f"      {et.value:<10} → {', '.join(prefs)}")
        print(f"      layout_source → {spec.parsers.selection.layout_source}")
        # 🔴 **이 YAML 값을 실행이 읽지 않는다** `[정정 2026-09-29 · P0-4a]`. chain·fallback 은
        # `./run.sh parse --chain a,b` 가 실행한다 — 여기 적은 chain 은 **CLI 인자로 옮겨 적어야** 돈다.
        # `selection`(유형별 채택·fusion) 은 여전히 실행 주체가 없고 `build_document` 가 둘 이상이면 선다.
        # ▲ `(미구현)` 표시는 **파서 얘기**다 — 설치 여부와 실행 여부를 뭉개지 않는다
        print("    ▲ **이 YAML 의 chain 은 실행이 안 읽는다** — `./run.sh parse --chain a,b` 에 옮겨 적어야 돈다 (P0-4a).")
        print("    🔴 **선택 정책(selection·fusion)은 실행되지 않는다** — 두 결과가 한 문서에 들면")
        print("       `build_document` 가 선다. 합칠 규칙은 P0-4b 가 근거를 잰 뒤 정한다 (RUNBOOK §2)")
    missing_parsers = sorted(
        {p for ls in spec.parsers.lanes.values() for p in ls.chain} - have_parsers
    )
    if missing_parsers:
        problems.append(f"파서 미구현: {', '.join(missing_parsers)} (Step 1)")

    # ── 3. 정규화 규칙 — 구현 존재 여부는 아직 못 잰다 ──────────────────
    have_rules = set(registry.available("normalizer")["normalizer"])
    if verbose:
        print(f"\n[3] 정규화 규칙 {len(spec.normalizer.rules)}개 "
              f"(원문 보관={spec.normalizer.keep_before_text})")
        for r in spec.normalizer.rules:
            print(f"    · {r:<24} {'있음' if r in have_rules else '미구현'}")
    missing_rules = [r for r in spec.normalizer.rules if r not in have_rules]
    if missing_rules:
        problems.append(f"정규화 규칙 미구현: {', '.join(missing_rules)} (Step 1)")

    # ── 4. 청커 레인 ───────────────────────────────────────────────────
    have_sources = set(registry.available("section_source")["section_source"])
    declared_sources = {cs.section_source for cs in spec.chunker.values() if cs.section_source}
    if declared_sources:
        if verbose:
            print("\n[4a] 구조 출처")
            for sname in sorted(declared_sources):
                print(f"    · {sname:<22} {'있음' if sname in have_sources else '미구현'}")
        missing_src = sorted(declared_sources - have_sources - {"none"})
        if missing_src:
            problems.append(f"구조 출처 미구현: {', '.join(missing_src)}")

    have_chunkers = set(registry.available("chunker")["chunker"])
    if verbose:
        print("\n[4] 청킹 (레인별)")
        for lane, cs in spec.chunker.items():
            tag = "" if cs.id in have_chunkers else " (미구현)"
            print(f"    · {lane.value:<7} {cs.id}{tag:<10} topology={cs.topology.value:<16} {cs.params}")
    missing_chunkers = sorted({cs.id for cs in spec.chunker.values()} - have_chunkers)
    if missing_chunkers:
        problems.append(f"청커 미구현: {', '.join(missing_chunkers)} (Step 1)")

    # ── 4b. 정제 — 청킹 뒤 단계 (D-020) ────────────────────────────────
    # **선언했는데 출력에 안 보이면 "설정을 바꿨는데 결과가 안 변한다" 가 된다.**
    # 비어 있을 때도 찍는다 — 빈 것과 안 본 것은 다르다
    have_refiners = set(registry.available("refiner")["refiner"])
    if verbose:
        print("\n[4b] 정제 (순서대로)")
        if not spec.refiner:
            print("    · (없음) — 지금까지의 동작 그대로")
        for i, rs in enumerate(spec.refiner, 1):
            tag = "" if rs.id in have_refiners else " (미구현)"
            print(f"    {i}. {rs.id}{tag:<10} {rs.params}")
    missing_refiners = sorted({rs.id for rs in spec.refiner} - have_refiners)
    if missing_refiners:
        problems.append(f"정제 미구현: {', '.join(missing_refiners)}")
    for bad in _bad_refiner_order(spec):
        problems.append(bad)

    # ── 4c. 임베딩 능력·정책 — 제약 그래프를 코드가 본다 ────────────────
    if verbose:
        print("\n[4c] 임베딩 능력·정책")
    for msg in _embedding_capability_problems(spec, verbose):
        problems.append(msg)

    # ── 5. 임베딩 모델 해결 — 이게 dry-run 의 핵심 ──────────────────────
    resolved: dict[str, object] = {}
    if verbose:
        print(f"\n[5] 임베딩 — 선언 '{spec.embedding.model}' via {spec.embedding.provider}")
    if spec.embedding.provider == "ollama" and spec.embedding.endpoint:
        tag, digest, dim = _resolve_ollama_model(spec.embedding.endpoint, spec.embedding.model)
        if tag is not None:
            # **모델이 말하는 값과 런타임이 주는 값을 둘 다 남긴다** (D-021 ②)
            eff, declared_ok = _probe_embedding_limit(
                spec.embedding.endpoint, tag, spec.embedding.max_input_tokens)
            resolved["embedding_declared_max_input_tokens"] = spec.embedding.max_input_tokens
            resolved["embedding_runtime_max_input_tokens"] = eff
            if verbose:
                d = spec.embedding.max_input_tokens
                print(f"    · 선언 한도   {d if d else '(미선언)'}")
                print(f"    · 런타임 실측 {eff}  ← **게이트가 쓰는 값**")
                # **재임베딩을 유발하는 축은 눈에 보여야 한다** (D-023)
                dp, qp = spec.embedding.document_prefix, spec.embedding.query_prefix
                print(f"    · 입력 원천   {spec.embedding.input_source}"
                      f"   · prefix doc={dp!r} query={qp!r}"
                      f"{'  ← 정책상 안 붙인다' if not dp and not qp else ''}")
            if d_over := _chunk_ceiling_over(spec, eff):
                problems.append(
                    f"청커 상한이 임베딩 런타임 한도를 넘는다 — {d_over} > {eff} "
                    f"(D-021: 조용히 자르지 않는다)")
            if spec.embedding.max_input_tokens and not declared_ok:
                problems.append(
                    f"선언 한도 {spec.embedding.max_input_tokens} 가 런타임에서 안 통한다 "
                    f"(실측 {eff}) — 선언값을 고치거나 그대로 두되 **게이트는 실측을 쓴다**")
        if tag is None:
            problems.append(
                f"Ollama 에서 '{spec.embedding.model}' 을 해결하지 못했다 "
                f"({spec.embedding.endpoint}) — 안 떠 있거나 모델이 없다"
            )
            if verbose:
                print("    ✗ 해결 실패 — Ollama 미기동 또는 모델 없음")
        else:
            resolved["embedding_model"] = tag
            resolved["embedding_digest"] = digest
            if dim:
                resolved["embedding_dim"] = dim
            if verbose:
                print(f"    → 해결됨: {tag}  digest={(digest or '')[:19]}  dim={dim}")
            if tag != spec.embedding.model:
                # 경고지 오류가 아니다. Spec 이 느슨한 건 의도다 — 다만 눈에 보여야 한다
                if verbose:
                    print(f"    ▲ Spec '{spec.embedding.model}' ≠ 실제 '{tag}' "
                          f"— Manifest 에 실제값이 기록된다 (D-006)")
    else:
        problems.append(f"provider={spec.embedding.provider} 해결 경로가 아직 없다")

    # ── 6. 인덱스 필터 필드가 Chunk 에 실제로 있나 ──────────────────────
    from rag.schema.chunk import Chunk
    chunk_fields = set(Chunk.model_fields)
    if verbose:
        print(f"\n[6] 인덱스 '{spec.index.id}' — 필터 선언 {spec.index.filterable}")
    for f in spec.index.filterable:
        root = f.split(".")[0].replace("section_root", "section_path")
        if root not in chunk_fields:
            problems.append(f"index.filterable 의 '{f}' 가 Chunk 스키마에 없다")

    # ── 7. 검색 설정 ───────────────────────────────────────────────────
    if verbose:
        r = spec.retriever
        print(f"\n[7] 검색 — mode={r.mode} dense_k={r.dense_k} sparse_k={r.sparse_k} "
              f"→ fusion={r.fusion.method}(d={r.fusion.dense_weight}/s={r.fusion.sparse_weight}) "
              f"→ final_k={r.final_k}")
        print(f"    판본 정책 = {r.version_policy}")

    # ── 8. 안 하는 것을 명시한다 ───────────────────────────────────────
    if verbose:
        print(f"\n[8] 이번 Spec 이 **안 도는** 구간")
        print(f"    · reranker  = {spec.reranker.get('id')}")
        print(f"    · generator = {spec.generator.get('id')}  (LLM 미검증 구간)")
        print(f"    · evaluation= {spec.evaluation or '(미확정)'}  — 평가셋 없음 (PLAN §7)")

    finished = datetime.now().astimezone()
    commit = _git("rev-parse", "HEAD")
    manifest = RunManifest(
        run_id=f"{spec.experiment_id}.dry",
        experiment_id=spec.experiment_id,
        spec_path=str(spec_path.relative_to(PROJECT_ROOT)) if spec_path.is_relative_to(PROJECT_ROOT) else str(spec_path),
        spec_hash=spec_hash,
        status=RunStatus.DRY_RUN,
        started_at=started,
        finished_at=finished,
        duration_sec=round((finished - started).total_seconds(), 3),
        git_commit=commit,
        git_dirty=(bool(_git("status", "--porcelain")) if commit else None),
        schema_version=rag.__schema_version__,
        python_version=platform.python_version(),
        platform=platform.platform(),
        resolved=resolved,
        # counts 는 비운다 — dry-run 이 건수를 적으면 실전 런과 구분이 안 된다
    )
    return manifest, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="rag-contract",
        description="실험 Spec 을 검증한다. 인자 없이 부르면 멈춘다 (CLAUDE.md 실험규칙 6).",
    )
    ap.add_argument("spec", nargs="?", help="실험 Spec YAML 경로")
    ap.add_argument("--dry-run", action="store_true",
                    help="대조만 하고 호출 없이 끝낸다. 지금은 이것만 지원한다")
    ap.add_argument("--json", action="store_true", help="Manifest 를 JSON 으로 출력")
    a = ap.parse_args(argv)

    if not a.spec:
        # 기본값으로 실전 런에 들어가지 않는다. 멈추고 무엇을 줘야 하는지 말한다
        ap.print_usage()
        print("\n멈췄다 — Spec 경로가 없다. 예: variants/EXP-001.yaml", file=sys.stderr)
        return 2
    if not a.dry_run:
        print("멈췄다 — 지금은 --dry-run 만 있다. 실전 런은 Step 1 이후.", file=sys.stderr)
        return 2

    path = Path(a.spec)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.is_file():
        print(f"멈췄다 — Spec 이 없다: {path}", file=sys.stderr)
        return 2

    manifest, problems = dry_run(path, verbose=not a.json)

    if a.json:
        print(manifest.model_dump_json(indent=2))
    else:
        print(f"\n{'─' * 68}")
        print(f"DRY-RUN {manifest.run_id}  schema v{manifest.schema_version}  "
              f"git={(manifest.git_commit or 'none')[:8]}"
              f"{'(dirty)' if manifest.git_dirty else ''}  {manifest.duration_sec}s")
        if problems:
            print(f"\n▲ 막히는 것 {len(problems)}건 — 실전 런 전에 해결한다")
            for p in problems:
                print(f"    ✗ {p}")
        else:
            print("\n● 막히는 것 없음")
        print("호출은 하지 않았다. 색인·검색·LLM 전부 미실행.")
        # 🔴 **이 Spec 의 어느 필드가 실행에 닿나** (P0-2 2e) — 선언할 수 있다고 실행되는 게 아니다
        from rag.contract.experiment import FIELD_STATUS, FieldStatus
        print(f"\n필드 상태 — 🔴 이 Spec 은 실행 러너가 읽지 않는다. 실행 정본은 recipe(ResolvedRecipe)")
        for name, (st, why) in FIELD_STATUS.items():
            mark = {FieldStatus.EXECUTABLE_VIA_RECIPE: "→", FieldStatus.DECLARED_BUT_NOT_WIRED: "○",
                    FieldStatus.UNSUPPORTED: "✗"}[st]
            print(f"    {mark} {name:<14} {st.value:<24} {why}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
