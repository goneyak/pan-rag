"""문서 프로파일 — **파싱 Recipe 를 고르기 전에 잰다.**

    ./run.sh profile <파일…>

🔴 **구성을 고르지 않는다. 사실만 낸다.** 다만 그 사실이 곧바로 결정을 가르는 자리
(북마크 유무 → 구조 어댑터 선택)는 **읽는 사람이 놓치지 않게 한 줄로 짚는다.**
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry                                          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="문서를 재서 DocumentProfile 을 낸다")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true", help="기계용 출력 (RUNBOOK §1 게이트)")
    ap.add_argument("--out", default="corpus/profiles",
                    help="Document Profile 을 둘 곳. §1 게이트가 **문서마다 있다** 를 요구한다")
    a = ap.parse_args()

    unavailable = registry.load_builtins()
    have = registry.available("profiler")["profiler"]
    if not have:
        print("✗ 프로파일러가 하나도 안 올라왔다.")
        for m, why in unavailable.items():
            print(f"    · {m}: {why}")
        return 1

    out = []
    for raw in a.paths:
        # 🔴 **심링크를 따라가지 않는다** — `runners/parse.py` 와 **같은 결함이었다**.
        # `.resolve()` 는 심링크를 따라가서 **코퍼스가 선언한 이름을 원본 파일명으로 덮어쓴다**.
        # 여기서는 `p.stem` 이 그대로 `DocumentProfile.document_id` 가 되므로
        # 파싱본(`parse.py`)과 프로파일의 **id 가 서로 달라진다** — §1 게이트가
        # *"문서마다 프로파일이 있다"* 를 id 로 맞춰보는데 조용히 어긋난다.
        # `abspath` 는 `..` 만 정규화하고 심링크는 그대로 둔다 — 코퍼스가 정한 이름이 남는다.
        p = Path(os.path.abspath(raw))
        if not p.is_file():
            print(f"✗ 없다: {p}")
            return 1
        picked = next((n for n in have if registry.get("profiler", n)().can_profile(p)), None)
        if picked is None:
            print(f"✗ {p.name}: 맡을 프로파일러가 없다 (있는 것: {have})")
            continue
        prof = registry.get("profiler", picked)().profile(p, p.stem)
        out.append(prof)
        if a.json:
            continue

        print(f"\n{p.name}  —  profiler={picked}")
        print(f"  형식          {prof.fmt} · {prof.size_bytes/1024:.0f}KB")
        print(f"  단위          {prof.unit} {prof.unit_count}")
        tl = {True: "있다", False: "없다", None: "확인 못 함"}[prof.has_text_layer]
        print(f"  text layer    {tl}"
              + (f" · 텍스트 없는 {prof.unit} {prof.empty_text_units}/{prof.unit_count}"
                 if prof.empty_text_units is not None else ""))
        ol = prof.has_native_outline
        ol_txt = "있다" if ol else ("없다" if ol is False else "확인 못 함")
        _oe = prof.metadata.get("outline_entries")
        # ▲ 건수는 **PDF 메타**다. 없는 포맷에서 `(None건)` 을 찍으면 "0건" 과 구분이 안 된다
        print(f"  네이티브 목차  {ol_txt}" + (f" ({_oe}건)" if _oe is not None else ""))
        # 🔴 **해상도는 이미지 코퍼스의 핵심 관측이다** — OCR/VLM 품질이 여기 걸린다.
        #    숫자만 적는다. "낮다/높다" 는 모델과 문서가 정한다
        _w, _h = prof.metadata.get("width"), prof.metadata.get("height")
        if _w and _h:
            print(f"  해상도        {_w}×{_h} ({_w*_h/1e6:.1f}MP)")
        elif prof.metadata.get("size_read") == "unmeasured":
            print(f"  해상도        **못 쟀다** — {prof.metadata.get('why')}")
        # 🔴 **여기서 '어디서 왔나' 가 갈린다** — 96 DPI 는 화면, 200~600 은 인쇄물 스캔.
        #    채널 1 이면 흑백(스캔 정황), 3 이상이면 컬러. 판정은 **읽는 쪽이 한다**
        _bits = [f"DPI {prof.metadata['dpi']}" if prof.metadata.get("dpi") else "DPI (메타에 없다)",
                 f"채널 {prof.metadata['channels']}" if prof.metadata.get("channels") else None,
                 f"{prof.metadata['bit_depth']}bit" if prof.metadata.get("bit_depth") else None,
                 str(prof.metadata.get("jpeg_mode") or prof.metadata.get("color_type") or ""),
                 ("EXIF 있다" if prof.metadata.get("has_exif") else "EXIF 없다")]
        _line = " · ".join(b for b in _bits if b)
        if _line:
            print(f"  이미지 메타    {_line}")
        creator = prof.metadata.get("creator")
        print(f"  생성기        {prof.producer or '(없다)'}"
              + (f"  ← {creator}" if creator and creator != prof.producer else ""))

        # 🔴 사실이 곧 결정을 가르는 자리만 짚는다. **구성을 고르지는 않는다**
        notes = []
        if ol is False:
            notes.append("네이티브 목차가 없다 → `pdf_outline` 어댑터가 **이 문서엔 무용**이다. "
                         "구조를 본문에서 추정하거나(heading_pattern) 없이 간다")
        if prof.has_text_layer is False:
            notes.append("text layer 가 없다 → OCR 계열이 필요하다. 텍스트 파서로는 빈 결과가 나온다")
        # 🔴 생성기 이름은 두 자리에 나뉘어 있다 — Producer 는 "Hancom PDF", Creator 는 "Hwp 2022".
        # 한쪽만 보면 놓친다 (실측: `hwp` 만 찾다가 이 문서를 놓쳤다)
        made_by = f"{prof.producer or ''} {prof.metadata.get('creator') or ''}".lower()
        if any(k in made_by for k in ("hwp", "hancom", "한컴")):
            notes.append("한컴 변환본이다 → 자간 삽입·글자 반복이 알려진 결함이다 (C-03). "
                         "정규화 규칙을 먼저 확인한다")
        for n in notes:
            print(f"  ▲ {n}")

    if a.json:
        print(json.dumps([p.model_dump(mode="json") for p in out], ensure_ascii=False, indent=2))

    # 🔴 **§1 게이트는 *"문서마다 Document Profile 이 있다"* 를 요구한다.**
    # 화면에만 있으면 다음 세션은 다시 재야 하고, 그때 값이 달라져도 모른다
    if out and a.out:
        d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
        for prof in out:
            (d / f"{prof.document_id}.profile.json").write_text(
                prof.model_dump_json(indent=2), encoding="utf-8")
        print(f"\n  → {a.out}/ 에 {len(out)}건 저장")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
