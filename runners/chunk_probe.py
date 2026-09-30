"""청커 연기 실행 — 실물 한 판본을 끝까지 통과시킨다.

**측정이 아니라 형태 확인이다.** 청크가 "좋은가" 는 골든셋으로 재야 하고, 여기서 보는 것은
*계약이 실물을 담는가* · *분포가 말이 되는가* 뿐이다.

🔴 **조립은 여기 없다** `[09-21 audit C1]`. 정본은 `rag/chunkers/build.py` 의
`build_chunks()` 다. 전엔 이 파일 **모듈 본문**이 조립을 했고, 그래서 import 가 곧 실행이라
쓰는 쪽 일곱이 `runpy.run_path` + `redirect_stdout` 으로 우회했다.
**이 파일은 이제 읽고 · 부르고 · 그린다.**

▲ **import 해도 아무 일도 일어나지 않는다.** 그게 이 리팩터링의 계약이다.
"""
from __future__ import annotations

import collections
import sys

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document, load_elements, load_structure
from rag.chunkers import build_chunks
from rag.context.citation import format_location   # 위치 표시는 렌더러 한 곳 (P-064 ⑦)

def probe(doc: str, *, chunk_args: dict):
    """코퍼스를 읽어 조립한다. **부르는 쪽이 쓰는 진입점이다** (`runpy` 가 아니라).

    🔴 **청커 축은 인자로만 받는다** (P0-2 2e) — 전엔 인자를 안 주면 `RAGKIT_TABLE_CHUNKER`·
    `RAGKIT_REPEAT_HEADER` 를 읽고, 없으면 `block`·`on` 을 골랐다. 그 fallback 이 **두 번째
    설정 통로**였다. 실행 러너는 `ResolvedRecipe.chunk_args()` 를, 탐침은 명시한 값을 넘긴다.
    """
    elements = load_elements(doc)
    # 🔴 PDF 원본을 다시 열지 않는다 — 파싱본의 outline 을 읽는다 (P-012).
    # 앞 판은 `PdfOutlineSource(find_pdf(DOC))` 였고 **PDF 가 아닌 코퍼스에서는
    # 구조가 통째로 없었다.** 지금 코퍼스엔 PDF 가 아예 없어 `find_pdf` 는 None 이었다
    outline = load_structure(doc)
    rh = "on" if chunk_args["repeat_header"] else "off"
    return build_chunks(elements, outline, **chunk_args), chunk_args["table_chunker"], rh


def recipe_chunk_args(argv: list[str]) -> tuple[list[str], dict]:
    """탐침 스크립트 공용 — argv 에서 `--recipe <id>` 를 **떼어** 청커 축을 풀고, 나머지 argv 를
    돌려준다. 🔴 `sys.argv` 를 덮어쓰지 않는다(v8 사고) — 스크립트는 돌려받은 목록을 읽는다.

    탐침은 구성 비교가 목적이라 자기 실험값(모델 목록 등)을 가질 수 있다. 다만 **청킹의
    기준점은 명시적으로** 받는다 — `--recipe` 가 없으면 선다(전엔 env · 없으면 block/on).
    """
    from wiring import resolve_recipe
    rest, ref, i = [], None, 0
    while i < len(argv):
        if argv[i] == "--recipe" and i + 1 < len(argv):
            ref, i = argv[i + 1], i + 2
            continue
        rest.append(argv[i])
        i += 1
    if not ref:
        raise SystemExit("🔴 `--recipe <id>` 가 필요하다 — 청커 축을 env·기본값에서 고르지 않는다 (P0-2)")
    r = resolve_recipe(ref, overrides={}, runtime={}, runner="probe")
    return rest, r.chunk_args()


def probe_args() -> tuple[str, dict]:
    """탐침 러너 공용 — `--recipe <id>` 에서 청커 축을 받는다. **env 를 안 읽는다.**

    탐침은 구성 비교가 목적이라 자기 실험값을 가질 수 있다. 다만 **청킹의 기준점은 명시적으로**
    받는다 — 안 주면 선다. 돌려주는 것: (문서, chunk_args)
    """
    import argparse
    from wiring import resolve_recipe
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("doc", nargs="?", default=None)
    ap.add_argument("--recipe", required=True, help="청커 축을 가져올 recipe")
    a, _rest = ap.parse_known_args()
    r = resolve_recipe(a.recipe, overrides={}, runtime={}, runner="probe")
    return (a.doc or default_document()), r.chunk_args()


def report(doc: str, res, elements_n: int, table_chunker: str, repeat_header: str) -> None:
    """그리는 것만 한다. **출력 형식이 계약이다** — 전후 동일해야 한다."""
    chunks, struct, rep = res.chunks, res.structure, res.resolve_report
    print(f"■ {doc} · 요소 {elements_n} · 노드 {len(struct.nodes)} "
          f"(매칭 {rep.matched}/{rep.total_marks} = {rep.match_rate*100:.0f}%)")
    print(f"\n청크 {len(chunks)}개  · 표 청커 **{table_chunker}**"
          + (f" · 반복헤더 **{repeat_header}**" if table_chunker in ("record", "both") else ""))
    print("  레인별:", dict(collections.Counter(c.lane.value for c in chunks)))
    toks = sorted(c.token_count for c in chunks)
    print(f"  토큰(추정) min {toks[0]} · p50 {toks[len(toks)//2]} · p90 {toks[int(len(toks)*.9)]} · max {toks[-1]}")
    print(f"  섹션 경로 있음: {sum(1 for c in chunks if c.section_path)}/{len(chunks)}")
    print(f"  bbox 있음:     {sum(1 for c in chunks if c.span.regions)}/{len(chunks)}")
    print(f"  32토큰 미만:   {sum(1 for c in chunks if c.token_count < 32)}")
    print(f"  맥락 붙은 도표: {sum(1 for c in chunks if c.metadata.get('context_element_count'))}")
    print(f"  빈 노드(요소 0): {sum(1 for n in struct.nodes if not n.element_ids)}/{len(struct.nodes)}")

    dupes = [k for k, v in collections.Counter(c.chunk_id for c in chunks).items() if v > 1]
    print(f"  chunk_id 중복:  {len(dupes)}건" + (f" → {dupes[:5]}" if dupes else ""))

    print("\n── 청크 표본 (레인별 1개씩) ──")
    seen_lane, sample = set(), []
    for c in chunks:
        if c.lane not in seen_lane:
            seen_lane.add(c.lane); sample.append(c)
    for c in sample:
        print(f"[{c.lane.value:<6}] {c.chunk_id}  {c.token_count}tok  {format_location(c.span.unit, c.span.page_start, c.span.page_end, c.span.external_ref, show_range=True)}")
        print(f"   path: {c.section_path}")
        print(f"   {c.content[:150].replace(chr(10),' / ')}")
        print()


def main() -> None:
    # 🔴 **판본 이름을 박지 않는다** — 없으면 코퍼스의 **첫 문서**다 (`_corpus` 가 정본)
    doc, args = probe_args()
    res, tc, rh = probe(doc, chunk_args=args)
    report(doc, res, len(res.by_id), tc, rh)


if __name__ == "__main__":
    main()
