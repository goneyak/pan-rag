"""층 1-a — **코퍼스 전체**를 잰다 (RUNBOOK §1-a). 의존성 `pydantic` 뿐.

    ./run.sh corpus-profile --facet-note "<축이 있나/없나 — 사람 말로>" \\
        [--facet-name edition --facet-ordered]   |   [--no-facet]

🔴 **축을 추측하지 않는다.** 파일 이름이 `<판본>_<쪽>` 꼴이라고 해서 kit 이 *"판본 축이 있다"*
고 정하면, 그건 `runners/parse.py` 가 *"이름에서 축을 추측하지 않는다"* 로 막아둔 것을
다른 자리에서 다시 하는 것이다. **코퍼스가 선언하고 kit 은 센다.**
`--facet-name` 을 주면 `DocumentProfile.document_id` 의 **접두**(`_` 앞)를 축 값으로 세고,
`--no-facet` 이면 축이 없다고 기록한다. 둘 다 없으면 **거부한다.**

🔴 **`--facet-note` 는 필수다.** §1-a 게이트가 *"축 유무가 **문장으로** 있다"* 를 요구한다.
값만 있으면 다음 사람이 *"왜 축이 없지?"* 를 다시 조사한다.

🔴 **modality 는 분모를 같이 담는다.** 파싱본이 있으면 `element` 기준으로 세고, 없으면
**안 쟀다(`None`)** 로 둔다 — 0 으로 채우면 *"figure 가 없는 코퍼스"* 로 읽힌다.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.schema.document import ParsedArtifact                    # noqa: E402
from rag.schema.profile import (CorpusProfile, DocumentProfile,    # noqa: E402
                                FacetSpec, ModalityRatio)

# 파서 원어 → 묶음. RUNBOOK §1-a 가 말하는 prose / table / figure 단위다.
# ▲ `rag/normalize/build.py` 의 TYPE_MAP 과 **같은 원어 집합**을 본다 — 거기 없는 원어는
#    `other` 로 센다. **버리지 않는다**: 안 센 것과 0 은 다르다
_GROUP = {
    "text": "prose", "paragraph": "prose", "heading": "prose",
    "section_header": "prose", "title": "prose", "list": "prose",
    "footnote": "prose", "page_header": "chrome", "page_footer": "chrome",
    "page_number": "chrome", "caption": "prose",
    "table": "table", "figure": "figure",
}


def _load_profiles(d: Path) -> list[DocumentProfile]:
    if not d.is_dir():
        return []
    return [DocumentProfile(**json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(d.glob("*.profile.json"))]


def _modality(parsed_dir: Path) -> ModalityRatio | None:
    """파싱본에서 modality 를 센다. **분모는 element.**

    ▲ 조각 파싱본과 묶은 파싱본이 같이 있으면 **두 번 센다.** 그래서 `merged_by` 가
      붙은 것이 있으면 **그쪽만** 쓴다 — 묶은 것이 곧 그 문서의 정본이다
    """
    if not parsed_dir.is_dir():
        return None
    arts = []
    for p in sorted(parsed_dir.glob("*.parsed.json")):
        try:
            arts.append(ParsedArtifact(**json.loads(p.read_text(encoding="utf-8"))))
        except Exception:
            continue                      # 읽을 수 없는 파싱본은 **세지 않는다**
    if not arts:
        return None
    merged = [a for a in arts if a.parser_config.get("merged_by")]
    if merged:
        srcs = {s for a in merged for s in
                str(a.parser_config.get("merged_sources", "")).split(",") if s}
        arts = merged + [a for a in arts if f"{a.document_id}.parsed.json" not in srcs
                         and not a.parser_config.get("merged_by")]

    counts: collections.Counter[str] = collections.Counter()
    total = 0
    for a in arts:
        for u in a.units():                 # 쪽 그릇·문서 그릇 둘 다 — raw_pages 만 보면 HTML·MD 가 0 이 된다
            for b in (u.blocks or []):
                total += 1
                counts[_GROUP.get(b.block_type, "other")] += 1
    return ModalityRatio(basis="element", total=total, counts=dict(counts))


def main() -> int:
    ap = argparse.ArgumentParser(description="층 1-a — 코퍼스 프로파일 (RUNBOOK §1-a)")
    ap.add_argument("--profiles", default="corpus/profiles")
    ap.add_argument("--parsed", default="corpus/parsed")
    ap.add_argument("--snapshot", default="corpus/snapshot.json")
    ap.add_argument("--out", default="corpus/corpus-profile.json")
    ap.add_argument("--facet-name", default=None,
                    help="1급 축의 이름. 값은 document_id 의 `_` 앞 접두로 센다")
    ap.add_argument("--facet-ordered", action="store_true", help="축에 순서가 있나 (시점은 있다)")
    ap.add_argument("--no-facet", action="store_true", help="축이 없다고 기록한다")
    ap.add_argument("--facet-note", required=True,
                    help="🔴 축 유무를 **사람 말로**. §1-a 게이트가 요구한다")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if bool(a.facet_name) == bool(a.no_facet):
        # 🔴 **둘 다 없으면 거부한다.** '안 정했다' 를 '축이 없다' 로 읽으면 안 된다
        raise SystemExit("  ✗ --facet-name 이나 --no-facet 중 **하나**를 준다 "
                         "(축을 kit 이 추측하지 않는다)")

    profs = _load_profiles(Path(a.profiles))
    if not profs:
        raise SystemExit(f"  ✗ {a.profiles} 에 Document Profile 이 없다 — "
                         f"`./run.sh profile <파일들>` 을 먼저 돌린다 (§1-b 가 먼저다)")

    snap_id = snap_ver = None
    sp = Path(a.snapshot)
    if sp.is_file():
        s = json.loads(sp.read_text(encoding="utf-8"))
        snap_id, snap_ver = s["source_snapshot_id"], s["corpus_version"]

    facet = None
    if a.facet_name:
        vals = {p.document_id.split("_")[0] for p in profs}
        facet = FacetSpec(name=a.facet_name, ordered=a.facet_ordered, values=len(vals))

    cp = CorpusProfile(
        source_snapshot_id=snap_id, corpus_version=snap_ver,
        document_count=len(profs),
        formats=dict(collections.Counter(p.fmt for p in profs)),
        # 메타데이터가 말하는 것만 모은다 — 본문으로 판정하지 않는다
        languages=sorted({p.language_hint for p in profs if p.language_hint}),
        facet=facet, facet_note=a.facet_note,
        modality=_modality(Path(a.parsed)),
        notes={
            # 파싱 Recipe 를 고르는 근거가 되는 집계만 — **판단은 안 한다**
            "units": dict(collections.Counter(p.unit for p in profs)),
            "no_text_layer_docs": sum(1 for p in profs if p.has_text_layer is False),
            "no_native_outline_docs": sum(1 for p in profs if p.has_native_outline is False),
            "resolutions": dict(collections.Counter(
                f"{p.metadata.get('width')}x{p.metadata.get('height')}"
                for p in profs if p.metadata.get("width"))),
            # 🔴 **코퍼스 단위에서는 "전부 같나 섞였나" 가 질문이다.**
            #    96 만 있으면 화면 출력 일색, 200~600 이 섞이면 조달 경로가 둘이라는 뜻이다
            "dpi": dict(collections.Counter(
                str(p.metadata.get("dpi", "(메타에 없다)")) for p in profs)),
            "channels": dict(collections.Counter(
                str(p.metadata.get("channels", "(못 쟀다)")) for p in profs)),
            "producers": dict(collections.Counter(p.producer or "(없다)" for p in profs)),
        })

    _show(cp)
    if a.dry_run:
        print("  ▲ dry-run — 쓰지 않았다")
        return 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(cp.model_dump_json(indent=2), encoding="utf-8")
    print(f"  → {out}")
    return 0


def _show(cp: CorpusProfile) -> None:
    print(f"■ Corpus Profile — 판 '{cp.corpus_version or '(스냅샷 없음)'}'")
    print(f"  스냅샷        {cp.source_snapshot_id or '🔴 **없다** — 층 0 을 안 세웠다'}")
    print(f"  문서          {cp.document_count}개 · 포맷 {cp.formats}")
    print(f"  언어(메타)     {cp.languages or '(메타데이터에 없다 — 본문으로 판정하지 않는다)'}")
    if cp.facet:
        f = cp.facet
        extra = "  ▲ **값이 1개다 — 이 코퍼스에서는 축 필터·축별 배분이 무의미하다**" \
            if f.values <= 1 else ""
        print(f"  축            {f.name} · 순서 {'있다' if f.ordered else '없다'} · 값 {f.values}개{extra}")
    else:
        print("  축            **없다**")
    print(f"  축 선언       {cp.facet_note}")
    if cp.modality:
        m = cp.modality
        r = m.ratio
        body = " · ".join(f"{k} {m.counts[k]}({r[k]:.1%})" for k in sorted(m.counts))
        print(f"  modality      분모 **{m.basis}** {m.total} — {body}")
    else:
        print("  modality      **안 쟀다** (파싱본이 없다) — 0 이 아니다")
    n = cp.notes
    print(f"  단위          {n.get('units')}")
    print(f"  text layer 없음 {n.get('no_text_layer_docs')}/{cp.document_count} · "
          f"네이티브 목차 없음 {n.get('no_native_outline_docs')}/{cp.document_count}")
    if n.get("resolutions"):
        print(f"  해상도        {n['resolutions']}")
    if n.get("dpi"):
        print(f"  DPI           {n['dpi']} · 채널 {n.get('channels')}")
    if n.get("producers"):
        print(f"  생성기        {n['producers']}")


if __name__ == "__main__":
    raise SystemExit(main())
