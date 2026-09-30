#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   infra/harness/ai/skills/tool-rag/scripts/golden_material.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""층 6 — 골든셋 **재료를 발췌**한다. 문항을 쓰기 전 단계다.

    ./run.sh golden-material \
        --parsed data/parsed/databricks --exclude 2026-08 --out material.json

이 스크립트는 문항을 쓰지 않는다. **어디를 보고 쓸지**를 정한다.
문항 문장은 문서를 읽고 나오는 것이라 코드가 못 만든다 — 그걸 만드는 척하면
"만든 사람이 평가도 함"이 코드로 굳는다.

세 가지를 낸다.

  1. **유형별 후보 자리** — 어느 페이지가 어떤 유형의 문항을 낳을 수 있나
  2. **구조 함정** — gold 로 쓰면 안 되는 자리. *파서 결함을 정답으로 굳히는 것*을 막는다
  3. **편중 점검** — 후보가 한 문서에 쏠려 있지 않나

⚠️ 2번이 이 스크립트의 존재 이유다. 실제로 겪은 것들이다.
   - 표의 **열 머리와 숫자가 다른 element** 다 → 숫자 표만 회수하면 연도를 모른다
   - 기호(`[ ]`)의 **정의가 각주에만** 있다 → 표만 회수하면 해석 근거가 없다
   - 같은 항목의 값이 문서마다 **자릿수가 튄다** → 소수점 누락 오독 의심

입력 스키마 — 파싱 jsonl 한 줄이 element 하나.
  필수  doc_id · text          선택  page · type
`type` 이 없으면 유형별 분해는 건너뛰고 밀집·반복만 낸다.
"""
from __future__ import annotations
import argparse, collections, html as htmlmod, json, pathlib, re, sys

TABLE_T = {"table"}
NOTE_T = {"footnote", "note"}
BODY_T = {"text", "paragraph", "body"}


def load(parsed: pathlib.Path) -> list[dict]:
    """폴더면 안의 *.jsonl 전부, 파일이면 그것 하나."""
    files = sorted(parsed.glob("*.jsonl")) if parsed.is_dir() else [parsed]
    out = []
    for f in files:
        for l in f.read_text().splitlines():
            if l.strip():
                out.append(json.loads(l))
    return out


def clean(s: str) -> str:
    """마크업을 걷어낸 평문 — 길이·패턴을 잴 때 태그가 끼면 다 틀어진다.
    엔티티도 푼다. 원문에 `<전망의 주요 전제>` 처럼 꺾쇠가 들어가 `&lt;` 로 인코딩된다."""
    return htmlmod.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or ""))).strip()


# ── 1. 유형별 후보 자리 ───────────────────────────────────────────────────
def dense_pages(els: list[dict], types: set, top: int) -> list[tuple]:
    """그 유형이 문자량으로 몰려 있는 (문서, 페이지) 상위."""
    by = collections.Counter()
    cnt = collections.Counter()
    for e in els:
        if e.get("type") in types:
            k = (e["doc_id"], e.get("page"))
            by[k] += len(clean(e.get("text", "")))
            cnt[k] += 1
    return [(k, n, cnt[k]) for k, n in by.most_common(top)]


def cross_doc_labels(els: list[dict], min_docs: int, top: int) -> list[tuple]:
    """여러 문서에 **반복되는 행 라벨** — 호 간 비교(temporal · crossref) 문항의 재료다.

    표의 첫 칸을 라벨로 본다. 같은 라벨이 여러 문서에 있으면 그 지표는
    '호마다 값이 다른' 축이 된다 — 시점 문항이 성립하는 유일한 조건이다."""
    lab = collections.defaultdict(set)
    where = collections.defaultdict(list)
    for e in els:
        if e.get("type") not in TABLE_T:
            continue
        for tr in (e.get("text") or "").split("</tr>"):
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)
            if not cells:
                continue
            head = clean(cells[0])
            # 라벨다운 것만 — 숫자로만 된 칸, 너무 길거나 짧은 것은 뺀다
            if not (2 <= len(head) <= 24) or re.fullmatch(r"[\d.,%\s()-]+", head):
                continue
            # 목차·섹션 제목을 뺀다 — `1. 주요 여건 점검` · `<작성 총괄>` 은 지표가 아니다
            if re.match(r"^[\dIVX]+[.)]\s", head) or head.startswith("<"):
                continue
            # **그 행에 수치 셀이 있어야 지표다.** 호마다 값이 달라야 시점 문항이 성립한다
            if not any(re.fullmatch(r"-?[\d,]+(?:\.\d+)?", clean(c).replace(",", "").strip()
                                    or "x") for c in cells[1:]):
                continue
            lab[head].add(e["doc_id"])
            where[head].append((e["doc_id"], e.get("page")))
    rows = [(h, sorted(d), where[h]) for h, d in lab.items() if len(d) >= min_docs]
    rows.sort(key=lambda r: -len(r[1]))
    return rows[:top]


# ── 2. 구조 함정 — gold 로 쓰면 안 되는 자리 ───────────────────────────────
def trap_headerless_table(els: list[dict]) -> list[tuple]:
    """열 머리가 **다른 element** 로 떨어져 나간 표.

    판정 — 같은 페이지에 ① `<th>` 만으로 이뤄진 짧은 표와 ② 데이터 표가 따로 있으면
    그 데이터 표는 혼자서는 어느 열이 무엇인지 말하지 못한다."""
    per = collections.defaultdict(list)
    for e in els:
        if e.get("type") in TABLE_T:
            per[(e["doc_id"], e.get("page"))].append(e)
    out = []
    for k, group in per.items():
        if len(group) < 2:
            continue
        heads = [g for g in group
                 if "<td" not in (g.get("text") or "") and "<th" in (g.get("text") or "")]
        datas = [g for g in group if "<td" in (g.get("text") or "")]
        if heads and datas:
            out.append((k, len(heads), len(datas),
                        clean(heads[0].get("text", ""))[:90]))
    return sorted(out)


SYM_DEF = re.compile(r"([\[\(][^\]\)]{0,3}[\]\)])\s*(?:내는|는|안은|안의|은)")


def trap_symbol_defined_only_in_note(els: list[dict]) -> list[tuple]:
    """기호의 **정의가 각주에만** 있는 자리.

    각주에서 `[ ]내는 …` 같은 정의를 찾고, 같은 페이지의 표가 그 기호를 쓰는지 본다.
    쓴다면 그 표는 각주 없이 해석 불가다 — 각주 유형 문항의 최상급 재료이자,
    표만 gold 로 잡으면 안 되는 경고다."""
    notes = collections.defaultdict(list)
    tables = collections.defaultdict(list)
    for e in els:
        k = (e["doc_id"], e.get("page"))
        if e.get("type") in NOTE_T:
            notes[k].append(clean(e.get("text", "")))
        elif e.get("type") in TABLE_T:
            tables[k].append(e.get("text") or "")
    out = []
    for k, ns in notes.items():
        for n in ns:
            m = SYM_DEF.search(n)
            if not m:
                continue
            sym = m.group(1)[0]                       # 여는 기호 하나로 본다
            if any(sym in t for t in tables.get(k, [])):
                out.append((k, m.group(0), n[:110]))
    return sorted(out)


def trap_digit_outlier(els: list[dict], min_docs: int) -> list[tuple]:
    """같은 행 라벨의 값이 문서마다 **자릿수가 튀는** 자리 — 소수점 누락 의심.

    한계: 진짜로 값이 큰 해와 구분하지 못한다. **의심 목록**이지 판정이 아니다.
    사람이 원본과 대조할 자리를 좁히는 용도다."""
    vals = collections.defaultdict(list)
    for e in els:
        if e.get("type") not in TABLE_T:
            continue
        for tr in (e.get("text") or "").split("</tr>"):
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)
            if len(cells) < 2:
                continue
            head = clean(cells[0])
            if not (2 <= len(head) <= 24) or re.fullmatch(r"[\d.,%\s()-]+", head):
                continue
            for c in cells[1:]:
                t = clean(c).replace(",", "")
                m = re.fullmatch(r"-?\d+(?:\.\d+)?", t)
                if m:
                    vals[head].append((e["doc_id"], e.get("page"), t))
    out = []
    for head, vs in vals.items():
        docs = {d for d, _, _ in vs}
        if len(docs) < min_docs:
            continue
        # 소수점 있는 값과 없는 값이 섞이고, 없는 쪽 절대값이 유독 크면 의심
        dec = [abs(float(v)) for _, _, v in vs if "." in v]
        ints = [(d, p, v) for d, p, v in vs if "." not in v]
        if not dec or not ints:
            continue
        hi = max(dec) * 8                              # 소수점 하나 날아가면 ~10배가 된다
        bad = [(d, p, v) for d, p, v in ints if abs(float(v)) > hi]
        if bad:
            out.append((head, round(max(dec), 2), bad[:4]))
    return sorted(out, key=lambda r: -len(r[2]))


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 재료 발췌")
    ap.add_argument("--parsed", required=True, type=pathlib.Path, help="파싱 jsonl 폴더 또는 파일")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="후보에서 뺄 doc_id — 편중된 문서를 여기 넣는다")
    ap.add_argument("--top", type=int, default=8, help="밀집 페이지를 몇 개씩 볼 것인가")
    ap.add_argument("--min-docs", type=int, default=3,
                    help="호 간 비교 후보로 인정할 최소 문서 수")
    ap.add_argument("--out", type=pathlib.Path, help="결과 json 을 남길 곳 (선택)")
    a = ap.parse_args()

    els = [e for e in load(a.parsed) if e.get("doc_id") not in set(a.exclude)]
    if not els:
        sys.exit("✗ element 가 없다 — --parsed 경로와 --exclude 를 확인한다")
    docs = sorted({e["doc_id"] for e in els})
    kinds = collections.Counter(e.get("type") for e in els)
    print(f"■ 재료  element {len(els):,}개 · 문서 {len(docs)}개 {docs}")
    if a.exclude:
        print(f"  제외  {a.exclude}  ← 편중 방지")
    print("  유형  " + " · ".join(f"{k} {v:,}" for k, v in kinds.most_common(8)))

    R: dict = {"docs": docs, "excluded": a.exclude}

    print("\n■ 1. 유형별 후보 자리")
    for name, types in (("table", TABLE_T), ("footnote", NOTE_T)):
        rows = dense_pages(els, types, a.top)
        R[f"dense_{name}"] = [{"doc": k[0], "page": k[1], "chars": n, "count": c}
                              for k, n, c in rows]
        print(f"\n  [{name}] 문자량 상위 {len(rows)}")
        for (d, p), n, c in rows:
            print(f"    {d} p.{p:<4} {n:>6,}자 / {c}개")

    cross = cross_doc_labels(els, a.min_docs, a.top * 2)
    R["cross_doc_labels"] = [{"label": h, "docs": d} for h, d, _ in cross]
    print(f"\n  [temporal · crossref] {a.min_docs}개 이상 문서에 반복되는 행 라벨 {len(cross)}")
    for h, d, _ in cross[:a.top]:
        print(f"    {h:<22} {len(d)}개 호  {d}")

    print("\n■ 2. 구조 함정 — 여기를 gold 로 쓰면 파서 결함이 정답이 된다")

    hl = trap_headerless_table(els)
    R["trap_headerless"] = [{"doc": k[0], "page": k[1], "header": h} for k, _, _, h in hl]
    print(f"\n  ① 열 머리가 떨어져 나간 표  {len(hl)}곳")
    for (d, p), nh, nd, head in hl[:a.top]:
        print(f"    {d} p.{p:<4} 헤더 {nh} + 데이터 {nd}  |  {head}")
    if hl:
        print("    → 데이터 표만 회수하면 어느 열이 무엇인지 모른다. 헤더를 같이 gold 에 넣는다")

    sy = trap_symbol_defined_only_in_note(els)
    R["trap_symbol_in_note"] = [{"doc": k[0], "page": k[1], "def": m} for k, m, _ in sy]
    print(f"\n  ② 기호 정의가 각주에만 있는 표  {len(sy)}곳")
    for (d, p), m, full in sy[:a.top]:
        print(f"    {d} p.{p:<4} {m!r}  |  {full}")
    if sy:
        print("    → 각주 유형 문항의 최상급 재료. 동시에 표만 gold 로 잡으면 안 되는 경고다")

    dg = trap_digit_outlier(els, a.min_docs)
    R["trap_digit"] = [{"label": h, "max_dec": mx,
                        "suspect": [{"doc": d, "page": p, "value": v} for d, p, v in b]}
                       for h, mx, b in dg]
    print(f"\n  ③ 자릿수가 튀는 값 — 소수점 누락 의심  {len(dg)}건")
    for h, mx, bad in dg[:a.top]:
        print(f"    {h:<22} 소수 최대 {mx}  ↔  " +
              " · ".join(f"{d} p.{p} = {v}" for d, p, v in bad))
    if dg:
        print("    → **의심 목록이지 판정이 아니다.** 원본 대조로만 갈린다. 갈리기 전엔 gold 에서 뺀다")

    print("\n■ 3. 편중 점검 — 후보가 한 문서에 쏠려 있나")
    sp = collections.Counter()
    for name in ("table", "footnote"):
        for r in R[f"dense_{name}"]:
            sp[r["doc"]] += 1
    tot = sum(sp.values()) or 1
    for d in docs:
        n = sp.get(d, 0)
        print(f"    {d:10} 후보 {n:>2}곳  {n/tot*100:4.0f}%")
    print("    → 특정 호가 절반을 넘으면 그 호를 --exclude 하고 다시 뽑는다")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(R, ensure_ascii=False, indent=1))
        print(f"\n→ {a.out}")
    print("\n다음 — 이 자리들을 읽고 문항을 쓴다. **span 은 손으로 옮겨 적지 않고 원문에서 뽑는다.**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
