"""장난감 코퍼스를 입구부터 **청킹까지** 한 번 돌린다(색인·검색·생성은 안 한다) — **"아무 문서에나 도나" 를 재는 자리.**

🔴 **품질을 재는 것이 아니다. 계약의 구멍을 찾는 것이다.** 그래서 문서 3개면 충분하다.
막히면 그 자리가 곧 남은 결합이고, `README.md` 의 표에 없던 것이면 새로 발견한 것이다.

축 이름이 `edition` 이 아니라 **`model`** 이다 — 앞 코퍼스는 시점(판본)이 축이었다.
그 차이에서 걸리는 것이 이 코퍼스를 쓰는 이유다.
"""
from __future__ import annotations

import hashlib
from _boot import ROOT                                            # noqa: F401,E402

from rag import registry                                          # noqa: E402
from rag.chunkers import assign_document_order                    # noqa: E402
from rag.normalize import build_elements                          # noqa: E402
from rag.schema.document import RawDocument                       # noqa: E402
from rag.structure import (NodeType, StructureResolver,          # noqa: E402
                           assign_elements)

DOCS = ROOT / "corpus.toy" / "docs"
UNIT = "block"          # 이 코퍼스의 위치 단위. 쪽이 없다
AXIS = "model"          # 🔴 축 이름이 edition 이 아니다


def raw(path: Path) -> RawDocument:
    body = path.read_bytes()
    return RawDocument(
        document_id=path.stem, source_path=str(path.relative_to(ROOT)),
        source_filename_raw=path.name,
        content_hash="sha256:" + hashlib.sha256(body).hexdigest(),
        mime_type="text/markdown", doc_type="manual",
        # ✅ **축을 이름 그대로 담는다** — 전에는 `edition`(시점) 에 제품 모델을 담아
        # **이름이 거짓**이었고, 담기긴 해서 조용히 지나갔다. 이제 축은 `facets` 가 갖는다
        facets={AXIS: path.stem.split("-")[-1]},
    )


def main() -> int:
    registry.load_builtins()
    parser = registry.get("parser", "markdown")()
    paths = sorted(DOCS.glob("*.md"))
    if not paths:
        print(f"✗ 문서가 없다: {DOCS}")
        return 1

    print(f"장난감 코퍼스 — 문서 {len(paths)}개 · unit={UNIT} · 축={AXIS}\n")
    all_els = []
    arts = {}
    for p in paths:
        doc = raw(p)
        if not parser.can_parse(doc):
            print(f"  ✗ {p.name}: 맡을 파서가 없다")
            return 1
        art = parser.parse(doc, p)
        arts[doc.document_id] = art
        els = build_elements(art, doc, unit=UNIT)
        all_els += els
        kinds = {}
        for e in els:
            kinds[e.element_type.value] = kinds.get(e.element_type.value, 0) + 1
        print(f"  ● {p.name:22} {art.status.value:8} element {len(els):>2}개  {kinds}")
        print(f"      위치 예시: unit={els[0].unit} page_no={els[0].page_no} ref={els[0].ref}")

    print(f"\n[층 3] element 합계 {len(all_els)}개")

    # ── 구조 — **파싱본의 outline 으로 세운다** (원본을 다시 열지 않는다)
    cfg = {"max_chars": 3000, "attach_context": False}
    chunks = []
    total_marks = matched = 0
    for doc_id in sorted({e.document_id for e in all_els}):
        els = [e for e in all_els if e.document_id == doc_id]
        art = arts[doc_id]
        src = registry.get("section_source", "parsed_outline")(unit=UNIT)
        st = src.build(DOCS / f"{doc_id}.md", doc_id, artifact=art)
        st, rep = StructureResolver().resolve(st, els)
        st = assign_elements(st, els)
        total_marks += rep.total_marks
        matched += rep.matched

        # 🔴 **노드마다 청킹한다.** 그래야 `section_path` 가 생긴다 —
        # ROOT 하나로 돌리면 문서명 한 칸뿐이고 청크 보강이 죽는다
        for node in st.nodes:
            owned = [e for e in els if e.element_id in node.element_ids]
            if not owned:
                continue
            path = [] if node.node_type is NodeType.ROOT else [node.title or ""]
            chunks += registry.get("chunker", "block")().chunk(
                owned, st, node, {**cfg, "section_path": path}) or []
    chunks = assign_document_order(chunks)
    print(f"\n[구조] 섹션 {total_marks}개 · 본문에 붙음 {matched} "
          f"({matched / total_marks:.0%})" if total_marks else "\n[구조] 섹션 없음")
    print(f"[층 4] chunk {len(chunks)}개")
    for c in chunks[:4]:
        print(f"      {c.chunk_id:34} {c.token_count:>3}tok  lane={c.lane.value:6} "
              f"section={c.section_path}")
    lanes = {}
    for c in chunks:
        lanes[c.lane.value] = lanes.get(c.lane.value, 0) + 1
    print(f"      레인 분포 {lanes}")
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids), f"chunk_id 충돌 {len(ids) - len(set(ids))}건"
    print(f"      chunk_id 유일성 ✅ {len(ids)}개")

    # 구조는 파싱본의 outline 을 읽는다(`parsed_outline`, P-012) — section_path 종류 수로 매칭이 됐는지 본다
    paths = {tuple(c.section_path) for c in chunks}
    empty = sum(1 for c in chunks if not c.section_path)
    print(f"\n  section_path 종류 {len(paths)}개 · 빈 것 {empty}/{len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
