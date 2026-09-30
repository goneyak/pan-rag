"""손실 리포트 — **파싱본이 청크까지 오면서 무엇을 잃는가.**

🔴 **품질을 재지 않는다. 손실을 센다.** 층마다 무엇이 들어가고 무엇이 나왔는지,
줄었으면 어디서 줄었는지. 그 숫자가 **다음에 무엇을 고칠지**를 정한다 —
추정으로 계약을 다시 짓지 않기 위해서다.

🔴 **여기의 `chunk` 는 파이프라인의 청크가 아니다.** 이 리포트는 손실을 보려고
`block` 청커로 **element 1:1** 로 자른다. 실제 파이프라인은 lane 별 전략이라
산문을 합치고, 그래서 **수가 다르다** — 실제 청킹은 `runners/chunk_probe.py` 가 센다.
섞어 읽으면 *"청크가 이만큼 나온다"* 가 거짓이 된다 `[실측 2026-09-18]`.

    ./run.sh loss <parsed.json> [--parser databricks_json] [--unit page]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

# 🔴 **합친 문서의 표시는 `_corpus` 가 정본이다** — 여기서 `"merged_sources"` 를
# 다시 쓰면 키가 두 곳이 되고, 한쪽만 바뀌면 이 리포트가 **조용히** 옛 기준을 쓴다
from _corpus import MERGED_SOURCES_KEY, SUFFIX                    # noqa: E402

from rag import registry                                          # noqa: E402
from rag.chunkers import assign_document_order                    # noqa: E402
from rag.chunkers.table_text import table_caption               # noqa: E402
from rag.representations import has_search_path, unreachable      # noqa: E402
from rag.schema.representation import EligibilityOutcome          # noqa: E402
from rag.normalize.build import UnsupportedBlockType, build_elements, locator_coverage   # noqa: E402
from rag.schema.document import (ParsedArtifact, ParserStatus,   # noqa: E402
                                 RawDocument)
from rag.structure.base import (DocumentStructure, NodeType,      # noqa: E402
                                StructureNode, StructureOrigin)


def bar(got: int, want: int) -> str:
    """보존율 한 칸. **잃은 것이 눈에 띄어야 한다.**"""
    if want == 0:
        return "   —  "
    pct = 100.0 * got / want
    mark = "✅" if got == want else ("▲" if pct >= 50 else "🔴")
    return f"{mark} {pct:5.1f}%"


def source_baseline(art: ParsedArtifact, src: Path) -> tuple[int | None, int | None, str]:
    """`[원본]` 줄의 기준 — (element 수, 선언 쪽수, 그 수가 어디서 왔는지 한 줄).

    🔴 **합친 문서는 `parser_config` 를 첫 조각에서 물려받는다** `[실측 2026-09-18]`.
    `pages_to_doc` 가 `{**arts[0].parser_config, ...}` 로 묶기 때문이다. 그래서
    `source_elements` 가 **조각 하나의 값**이고, 그걸 문서 전체의 기준으로 읽으면
    쪽 보존율이 **500%** 로 나온다 — 분자가 5쪽, 분모가 조각 하나의 1쪽이라서다.
    **데이터는 정상이다. 기준을 잘못 읽은 것이다.**

    그래서 합친 문서면 물려받은 값을 **쓰지 않는다.** 부품 파싱본이 옆에 있으면
    거기서 **합쳐 세고**, 하나라도 없으면 **안 쟀다고 말한다** —
    🔴 0 으로도, 물려받은 값으로도 뭉개지 않는다 (`section_match_audit` 의 `NOT_MEASURED` 와 같은 규율).
    """
    cfg = art.parser_config or {}
    raw = cfg.get(MERGED_SOURCES_KEY)
    if not raw:
        return cfg.get("source_elements"), cfg.get("declared_pages"), "파서가 남긴 값"

    # `pages_to_doc` 는 쉼표로 이은 **파일명** 문자열을 넣는다. 목록으로 바뀌어도 받는다
    names = [str(n).strip() for n in (raw if isinstance(raw, list) else str(raw).split(","))]
    names = [n if n.endswith(SUFFIX) else f"{n}{SUFFIX}" for n in names if n]
    els = pages = 0
    for n in names:
        part = src.parent / n
        try:
            pcfg = json.loads(part.read_text(encoding="utf-8")).get("parser_config") or {}
        except (OSError, ValueError):
            return None, None, f"합친 문서인데 부품 파싱본을 못 읽었다 ({n}) — **안 쟀다**"
        pe, pp = pcfg.get("source_elements"), pcfg.get("declared_pages")
        if pe is None or pp is None:
            return None, None, f"합친 문서인데 부품이 원본 수를 안 남겼다 ({n}) — **안 쟀다**"
        els += int(pe)
        pages += int(pp)
    return els, pages, f"부품 {len(names)}개 합계 — 물려받은 값이 아니다"


def main() -> int:
    ap = argparse.ArgumentParser(description="ParsedArtifact → element → chunk 손실 리포트")
    ap.add_argument("parsed", help="`./run.sh parse` 가 낸 ParsedArtifact JSON")
    ap.add_argument("--unit", default="page", help="이 코퍼스의 위치 단위")
    a = ap.parse_args()

    src = Path(a.parsed).resolve()
    registry.load_builtins()

    # 🔴 **파서를 다시 돌리지 않는다.** 파싱본이 정본이고, 여기는 그 뒤를 잰다.
    # 전에는 벤더 원본을 받아 파서를 재실행했다 — 그러면 `parse` 의 출력과
    # `loss` 의 입력이 **다른 형식**이 되어 단계가 맞물리지 않는다 (2026-09-16 실측)
    art = ParsedArtifact.model_validate_json(src.read_text(encoding="utf-8"))
    if art.status is ParserStatus.FAILED:
        print(f"✗ 파싱 실패로 기록된 파일이다: {art.error}")
        return 1
    doc_id = art.document_id
    doc = RawDocument(
        document_id=doc_id, source_path=str(src), source_filename_raw=src.name,
        content_hash="sha256:" + hashlib.sha256(src.read_bytes()).hexdigest(),
        mime_type="application/json", doc_type="unknown")

    blocks = [b for u in art.units() for b in (u.blocks or [])]   # 쪽 없는 그릇도 센다
    # **파싱 이전 수**. 없으면 잴 수 없다 — 0 으로 뭉개지 않고 없다고 표시한다.
    # 🔴 합친 문서는 물려받은 값을 안 쓴다 — `source_baseline` 머리말
    source_n, declared_pages, origin = source_baseline(art, src)

    print(f"손실 리포트 — {src.name}  (parser={art.parser_id} · unit={a.unit})\n")
    print(f"[원본]  element {source_n if source_n is not None else '?':>4} · "
          f"선언 쪽수 {declared_pages if declared_pages is not None else '?'}"
          f"   ← {origin}"
          + ("" if source_n is not None
             else "\n        ▲ **안 쟀다는 뜻이지 0 이 아니다** — 아래 보존율의 분모가 없다"))
    # ▲ 쪽 수는 쪽 그릇(`raw_pages`)만 센다 — 선언 쪽수와 대조하는 자리다. 문서 그릇은 따로 적는다
    print(f"[층 2]  block   {len(blocks):>4} · RawPage {len(art.raw_pages)} · RawUnit {len(art.raw_units)}"
          f"   쪽 {bar(len(art.raw_pages), declared_pages or 0)}"
          f"  ← element 없는 쪽은 만들지 않는다(표지·간지)")

    b_bbox = sum(1 for b in blocks if b.bbox)
    b_conf = sum(1 for b in blocks if b.extra.get("confidence") is not None)
    b_desc = sum(1 for b in blocks if b.extra.get("description"))
    b_type = Counter(b.block_type for b in blocks)

    # ── 층 3 — 공통 형태
    try:
        els = build_elements(art, doc, unit=a.unit)
    except UnsupportedBlockType as e:
        print(f"\n🔴 층 3 에서 멈췄다 — {e}")
        return 2
    e_bbox = sum(1 for e in els if e.region)
    e_conf = sum(1 for e in els if e.confidence is not None)
    e_desc = sum(1 for e in els if e.description)
    e_type = Counter(e.element_type.value for e in els)

    print(f"[층 3]  element {len(els):>4}"
          f"                 개수 {bar(len(els), len(blocks))}")
    # 위치를 얼마나 모르나 (P-064) — 없어도 검색은 된다. 인용이 "위치 미상" 으로 떨어지는 수다
    cov = locator_coverage(els)
    print(f"        위치    정확 {cov['exact']} · 부분(ref 만) {cov['partial']} · 없음 {cov['none']}"
          + ("   ▲ 위치 없는 element 는 인용이 문서 수준으로 떨어진다" if cov["none"] else ""))
    print(f"        bbox        {e_bbox:>4}/{b_bbox:<4}        {bar(e_bbox, b_bbox)}")
    print(f"        confidence  {e_conf:>4}/{b_conf:<4}        {bar(e_conf, b_conf)}")
    print(f"        description {e_desc:>4}/{b_desc:<4}        {bar(e_desc, b_desc)}")

    # ── 층 4 — 청크
    cfg = {"max_chars": 3000, "attach_context": False}
    root = StructureNode(node_id=f"{doc_id}::root", document_id=doc_id, node_type=NodeType.ROOT,
                         title=doc_id, level=0, order=0, source=StructureOrigin.NONE,
                         element_ids=[e.element_id for e in els])
    struct = DocumentStructure(document_id=doc_id, nodes=[root])
    chunks = assign_document_order(
        registry.get("chunker", "block")().chunk(els, struct, root, cfg) or [])
    c_bbox = sum(1 for c in chunks if c.span.regions)
    # 🔴 **이 수를 실제 청킹으로 읽지 않는다** `[실측 2026-09-18]` — 여기는 손실을 보려고
    # `block` 청커로 element 1:1 로 자른다. 파이프라인은 lane 별 전략이라 산문을 합쳐
    # 수가 훨씬 적다(같은 문서에서 90 vs 29). 화면에 안 적으면 다음 사람이 이걸 청크 수로 읽는다
    print(f"[층 4]  chunk   {len(chunks):>4}"
          f"                 개수 {bar(len(chunks), len(els))}"
          f"  ← **block 청커 · element 1:1**")
    print("        ▲ **파이프라인 청크 수가 아니다** — 실제 청킹은 lane 별 전략이라 "
          "산문을 합친다. 그 수는 `chunk_probe` 가 센다")
    print(f"        bbox        {c_bbox:>4}/{e_bbox:<4}        {bar(c_bbox, e_bbox)}")

    # 🔴 **개수 보존은 절반의 진실이다** `[실측 2026-09-16]`.
    # 본문이 빈 청크도 개수로는 살아 있다 — 색인에 들어가지만 **아무것도 못 찾게 한다.**
    # `content_raw` 가 원문이고 `content` 는 제목 보강본이라, 보강만 남은 것을 여기서 가른다
    # 🔴 **유일성이 깨지면 개수는 그대로인데 색인에서 덮어써진다** `[실측 2026-09-16]`.
    # 282개가 27개로 뭉갠 적이 있다 — `element_id` 꼬리가 쪽마다 0 부터 다시 시작해서다
    ids = [c.chunk_id for c in chunks]
    print(f"        id 유일성    {len(set(ids)):>4}/{len(ids):<4}        {bar(len(set(ids)), len(ids))}"
          f"  ← 깨지면 색인에서 **조용히** 덮어써진다")

    # ▲ **이 수는 진단용이지 게이트가 아니다** — 게이트는 아래 §3 의 "검색 경로 없음" 이다.
    # 도표는 본문이 없어도 생성 표현으로 검색된다 (P-014)
    hollow = [c for c in chunks if not (c.content_raw or "").strip()]
    print(f"        본문 있음    {len(chunks) - len(hollow):>4}/{len(chunks):<4}"
          f"        {bar(len(chunks) - len(hollow), len(chunks))}")

    # ── 층 4 곁 — 🔴 **직렬화가 조용히 버리는 것** (C-6)
    # `serialize()` 는 `<tr>` 만 순회한다. `<caption>` 은 **한 번도 안 읽힌다.**
    # Base·N·단위를 caption 에 두면 **모집단 정보가 청크에 한 글자도 안 실린다.**
    # `[실측 2026-09-22]` 표 감사의 *"숫자 105→98"* 로 뒤늦게 드러났다 — 그때까지
    # **어디에도 안 적혀 있었다.** ⇒ 최소한 여기가 센다 (C-6 이 요구한 선)
    # ▲ 표 원문은 `table_html` 이다 — `text` 는 표에서 비어 있다 (스키마가 강제한다)
    caps = [(e.element_id, cap) for e in els
            if (cap := table_caption(e.table_html or ""))]
    if caps:
        print(f"        ● caption 있음 {len(caps):>2}건"
              f"                      → 직렬화 첫 줄 `[caption] …` 로 실린다 (P0-6 ⑥b · 2026-09-29)")
        for eid, cap in caps[:3]:
            print(f"            · {eid}: {cap[:60]}")
        if len(caps) > 3:
            print(f"            … 외 {len(caps) - 3}건")
    else:
        # ▲ **"0건" 과 "안 쟀다" 를 가른다** — caption 자체가 없는 코퍼스면 0 이 맞다
        print("        caption 버려짐    0건"
              "                      ← 이 파싱본에 `<caption>` 이 없다")

    # ── 층 4.5 — 표현 sidecar (§3). 🔴 **본문 유무가 검색 가능성이 아니다**
    # 도표는 원문이 없고 생성 설명만 있다. 그 설명이 표현으로 붙으면 **표현이 검색 경로**다.
    # 그래서 §3 이후의 게이트는 "본문 있음" 이 아니라 **"검색 경로 있음"** 이다
    by_id = {e.element_id: e for e in els}
    reps = registry.get("enricher", "description")().enrich(chunks, by_id, {})
    verdicts = registry.get("eligibility", "rules")().judge(chunks, reps, {})
    gen = [r for r in reps if r.generated]
    dropped = {v.chunk_id for v in verdicts
               if v.representation_id is None
               and v.outcome is EligibilityOutcome.EXCLUDED_BY_RULE
               and not has_search_path(v.chunk_id, verdicts)}
    lost = unreachable([c.chunk_id for c in chunks], verdicts)
    print(f"[층 4.5] 표현    {len(reps):>4}"
          f"                 생성물 {len(gen)}/{len(reps)}"
          f"  ← 전부 `generated_by` 와 원본 locator 를 든다 (스키마가 강제)")
    # 🔴 **두 수를 절대 합치지 않는다** — 규칙으로 뺀 것은 설계대로이고,
    # 못 찾게 된 것은 결함이다. 합쳤더니 머리말·꼬리말 56개가 손실로 잡혔다 `[실측 2026-09-17]`
    print(f"        규칙으로 제외 {len(dropped):>3}/{len(chunks):<4}"
          f"                 ← 설계대로다 (머리말·꼬리말 등). **손실이 아니다**")
    print(f"        🔴 검색 경로 없음{len(lost):>2}/{len(chunks):<4}"
          f"        {bar(len(chunks) - len(lost), len(chunks))}"
          f"  ← **§3 게이트. 0 이어야 한다**")
    for cid in lost[:3]:
        why = next((v.reason for v in verdicts
                    if v.chunk_id == cid and v.representation_id is None), "?")
        print(f"            {cid:<34} {why}")

    # ── 유형별로 어디서 죽었나 — **합계는 원인을 안 알려준다**
    # 원어 여럿이 한 공통 유형으로 합쳐지므로(section_header+title → heading) 공통 유형으로 센다
    from rag.normalize.build import TYPE_MAP
    raw_of: dict[str, list[str]] = {}
    for raw_t in b_type:
        raw_of.setdefault(TYPE_MAP[raw_t].value, []).append(raw_t)
    chunked = Counter(c.element_type.value for c in chunks)
    hollow_by = Counter(c.element_type.value for c in hollow)

    print(f"\n{'공통 유형':<14}{'층2':>5}{'층3':>6}{'층4':>6}{'본문없음':>8}   원어 · 진단"
          f"\n  (층4 = 위와 같은 **block 청커 · element 1:1** 기준)")
    print("  " + "─" * 70)
    for common, raws in sorted(raw_of.items(), key=lambda kv: -sum(b_type[r] for r in kv[1])):
        n2 = sum(b_type[r] for r in raws)
        n3, n4, nh = e_type.get(common, 0), chunked.get(common, 0), hollow_by.get(common, 0)
        note = " · ".join(raws)
        if n3 < n2:
            note += "  🔴 층 3 에서 버려짐"
        elif n4 < n3:
            note += "  🔴 청크가 안 됨 — 검색에 안 나온다"
        elif nh:
            note += f"  🔴 **{nh}개가 본문 없이 색인된다** — 원문이 없고 생성 설명만 있는 것"
        print(f"  {common:<12}{n2:>5}{n3:>6}{n4:>6}{nh:>8}   {note}")

    if hollow:
        print(f"\n🔴 본문 없는 청크 {len(hollow)}개 — 예시")
        for c in hollow[:3]:
            e = next((x for x in els if x.element_id in c.lineage.element_ids), None)
            d = (e.description or "")[:52] if e else ""
            print(f"    {c.chunk_id:34} content={c.content!r}")
            if d:
                print(f"       └ description 은 있다: {d!r}…  ← 색인에 못 간다")
        print("    ⇒ `enricher`·`eligibility` 슬롯이 0개라 생성 설명이 검색으로 못 간다 (parts 참조)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
