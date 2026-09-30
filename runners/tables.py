"""표 감사 — **표에서 무엇이 살아남는가.** (RUNBOOK §2 게이트: *표 헤더 소실*)

    ./run.sh tables <parsed.json>

🔴 **"표 10개가 살아남았다" 는 절반의 진실이다.** 개수가 아니라 **구조**를 본다 —
행·열·헤더·병합·숫자. 여기서 손실이 나오면 그때 구조화 표(`TableData`)를 연다.
손실이 없으면 대공사를 안 해도 된다는 것이 **측정으로** 확정된다.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.chunkers.table_text import (caption_status, cell_numbers, logical_widths,   # noqa: E402
                                     parse_rows, ragged_rows, serialize)
from rag.context.citation import render_locator                    # noqa: E402
from rag.schema.document import Locator, ParsedArtifact            # noqa: E402

# 🔴 **`[\s>]` 가 `[^>]*>` 가 아닌 이유** (C-5 · `[09-22 실측]`) — `<t[hd][^>]*>` 는
# **`<thead>` 에도 걸린다.** 그래서 `<thead>` 가 있는 표마다 원본 셀이 **+1** 로 세어지고,
# 손실이 없는데 *"셀 22→21"* 로 찍혔다(6쪽에서 5/10 표). 태그 이름 **직후**를 본다.
TAG_TD = re.compile(r"<t[hd][\s>]", re.I)
TAG_TH = re.compile(r"<th[\s>]", re.I)
SPAN = re.compile(r"(rowspan|colspan)\s*=\s*[\"']?(\d+)", re.I)
NUM = re.compile(r"\d[\d,.]*")


def main() -> int:
    ap = argparse.ArgumentParser(description="표의 구조가 직렬화에서 살아남는지 잰다")
    ap.add_argument("parsed", help="`./run.sh parse` 가 낸 ParsedArtifact JSON")
    ap.add_argument("--show", type=int, default=0, help="손실 난 표를 n개까지 펼쳐 보여준다")
    a = ap.parse_args()

    art = ParsedArtifact.model_validate_json(Path(a.parsed).read_text(encoding="utf-8"))
    # 위치 표시는 렌더러 한 곳 (P-064 ⑦) — 쪽 그릇은 `p.N`, HTML 표는 그 **블록의** DOM 경로.
    # 문서 그릇의 "document" 를 보이면 표마다 같은 말이 찍힌다 — 블록 ref 가 있으면 그걸 쓴다
    def where(u, b) -> str:
        if u.locator is not None and u.locator.index is not None:
            return render_locator(u.locator)
        ref = b.extra.get("ref")
        return render_locator(Locator(unit=u.element_unit, ref=ref)) if (ref and u.locator is not None) \
            else render_locator(None)
    tables = [(where(u, b), b) for u in art.units() for b in (u.blocks or [])
              if b.block_type == "table"]
    if not tables:
        print("표가 없다 — 이 게이트는 해당 없음")
        return 0

    print(f"표 감사 — {Path(a.parsed).name}  (표 {len(tables)}개)\n")
    print(f"  {'#':>2} {'위치':>3} {'행':>3} {'열':>7} {'헤더':>5} {'병합':>5} "
          f"{'셀':>9} {'숫자':>9}  진단")
    print("  " + "─" * 74)

    bad_cells = bad_num = ragged = no_header = merged = 0
    cap_present = cap_dropped = 0
    losses = []
    for i, (page, b) in enumerate(tables, 1):
        html = b.html or ""
        rows = parse_rows(html)
        text = serialize(html)

        src_cells = len(TAG_TD.findall(html))
        out_cells = sum(len(c) for _, c in rows)
        # 🔴 **논리적 열 수를 센다** — `colspan=4` 인 셀은 텍스트로 한 번 나오지만
        # 표에서는 4칸이다. 텍스트 셀만 세면 정상인 표가 "어긋났다" 로 잡힌다
        widths = logical_widths(html) or [len(c) for _, c in rows]
        wide = sorted(Counter(widths).items(), key=lambda kv: -kv[1])
        col_txt = f"{wide[0][0]}" if len(wide) == 1 else f"{min(widths)}~{max(widths)}"
        has_th = bool(TAG_TH.search(html))
        spans = SPAN.findall(html)
        span_n = sum(int(v) - 1 for _, v in spans)

        # 🔴 **셀 본문의 숫자만** 센다 (P0-6 ③ · `[2026-09-29 실측]`). 전엔 태그를 공백으로 바꾼 전체 HTML
        # 에서 세서 `<caption>` 의 날짜가 분모에 들었다 — kari 31→22 · 43→37 은 전부 caption 이었고
        # 셀 값은 하나도 안 잃었다. caption 은 **따로** 센다(아래 `cap`) — 다른 사건이다
        src_nums = cell_numbers(html)
        out_nums = NUM.findall(text)
        src_num, out_num = len(src_nums), len(out_nums)
        # 셀에 있던 숫자가 직렬화에 **없다** — 사라졌거나 **붙었다**(`3,320<br>2,325` → `3,3202,325`).
        # 개수만 보면 접합은 "감소" 로만 보이고 원인이 안 드러난다 — 집합 차이를 같이 든다
        gone = sorted(set(src_nums) - set(out_nums))
        cap = caption_status(html, text)
        if cap != "none":
            cap_present += 1
        if cap == "dropped":
            cap_dropped += 1

        notes = []
        # 🔴 **늘어난 것은 손실이 아니다** — `rowspan` 전파로 병합된 값이 아래 행에 복원된다.
        # 줄어든 것만 손실이다 (이 구분을 안 하면 고친 것이 손실로 잡힌다)
        if out_cells < src_cells:
            notes.append(f"🔴 셀 {src_cells}→{out_cells}")
            bad_cells += 1
        elif out_cells > src_cells:
            notes.append(f"✅ 병합 복원 {src_cells}→{out_cells}")
        # 🔴 **숫자도 셀과 같은 3분기다** (C-7 · `[09-22 실측]`) — 전엔 `!=` 라 **증가도 손실**로 찍었다.
        # `<th rowspan="2">'24년 Total</th>` 처럼 머리글에 숫자가 든 병합 셀이 아래 행으로
        # 복제되면 숫자가 는다. 38쪽 48개 표에서 잡힌 4건이 **전부 증가**였고 실제 감소는 0 이었다.
        if out_num < src_num or gone:
            notes.append(f"🔴 셀 숫자 {src_num}→{out_num}" + (f" (직렬화에 없는 값 {len(gone)}: {gone[:3]}…)" if gone else ""))
            bad_num += 1
        if cap == "dropped":
            notes.append("▲ caption 탈락")
        if len(set(widths)) > 1:
            # 🔴 **원인을 가른다.** 직렬화는 이제 병합을 자리로 계산한다(그리드).
            # 그래도 열 수가 다르면 **원문 HTML 자체가 모순**이다 — 파서 품질 문제이고
            # 직렬화로는 못 고친다. 둘을 뭉개면 고칠 수 없는 것을 고치려 든다
            notes.append(f"▲ 원문 열 수가 불규칙 {min(widths)}~{max(widths)} — **파서 출력 결함**")
            ragged += 1
        if not has_th:
            notes.append("▲ 헤더 표시(`<th>`)가 없다")
        if (rg := ragged_rows(b.html or "")):
            # 직렬화 뒤 칸 수가 행마다 다르다 — 헤더-값 대응이 밀린다. `serialize(strict=True)` 면 여기서 선다
            notes.append(f"🔴 칸 수 불일치 {len(rg)}행(예: 행 {rg[0][0]} {rg[0][1]}칸 ≠ {rg[0][2]})")
            no_header += 1
        if spans:
            notes.append(f"· 병합 {len(spans)}곳(+{span_n}칸)")
            merged += 1
        if notes:
            losses.append((i, page, html, text, notes))

        print(f"  {i:>2} {page:>3} {len(rows):>3} {col_txt:>7} "
              f"{'th' if has_th else '—':>5} {len(spans):>5} "
              f"{src_cells:>4}→{out_cells:<4} {src_num:>4}→{out_num:<4}  "
              + " · ".join(notes))

    n = len(tables)
    print(f"\n  셀 손실 {bad_cells}/{n} · 셀 숫자 손실 {bad_num}/{n} · caption 있음 {cap_present}/{n} · "
          f"caption 탈락 {cap_dropped}/{n} · 열 어긋남 {ragged}/{n} · 헤더 없음 {no_header}/{n} · 병합 있음 {merged}/{n}")

    ours = "🔴 직렬화가 셀 값을 잃거나 붙인다" if (bad_cells or bad_num) else "✅ 직렬화는 셀 값을 안 잃는다"
    print(f"\n  RUNBOOK §2 게이트 (표 헤더 소실)")
    print(f"    · 우리 책임 — {ours}  (셀 {bad_cells}/{n} · 셀 숫자 {bad_num}/{n})")
    if cap_dropped:
        print(f"    · ▲ **caption 탈락 {cap_dropped}/{n}** — 표 자체의 제목·시점·단위가 검색 입력에 안 실린다. "
              f"셀 값 손실과 **다른 사건**이다 (P0-6 ⑥b)")
    if ragged:
        print(f"    · 🔴 **파서 출력 결함 {ragged}/{n}** — 원문 HTML 의 열 수가 행마다 다르다.")
        print(f"         `rowspan` 범위와 실제 행 구조가 안 맞는 경우가 있다. **직렬화로는 못 고친다.**")
    if merged:
        print(f"    · 병합이 있는 표 {merged}/{n} — `rowspan` 값은 아래 행으로 **복제된다**")
    # 🔴 결론은 **조건부**다 `[2026-09-29 정정]` — 전엔 무조건 찍혀 "직렬화가 잃는다" 와 같이 나왔다
    if not (bad_cells or bad_num):
        print(f"\n  ⇒ 구조화 표(TableData)를 열 근거는 **여기 없다.** 셀 값·숫자가 살아 있고,")
        print(f"     헤더-값 대응은 그리드 계산으로 복원된다." + (" 남은 것은 **파서 쪽 문제**다." if ragged else ""))
    else:
        print(f"\n  ⇒ 🔴 **직렬화가 셀 값을 잃거나 붙인다 — 먼저 직렬화를 고친다.** TableData 판정은 그 뒤에 다시 한다.")
        print(f"     (값이 사라진 게 아니라 붙은 것이면 `<br>`·블록 태그 구분자 문제다 — `table_text.strip_markup`)")

    for i, page, html, text, notes in losses[:a.show]:
        print(f"\n── 표 {i} ({page}) ─ {' · '.join(notes)}")
        print("  원문:", html[:200].replace("\n", " "))
        print("  직렬:", text[:200].replace("\n", " | "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
