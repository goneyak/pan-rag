"""골든셋 gold_spans 가 파싱 결과에 있는지 전수 대조 — 오독을 찾아낸다.

**dev 만 읽는다.** held-out 은 봉인이다.

정규화는 study-rag `_QA.md` 의 v2 규약을 따른다 —
태그 제거 · NFKC · 대시/가운뎃점 접기 · 공백 제거. v1(공백만)은 HTML 표 span 24건을 침묵 실패시켰다.

부재를 두 종류로 가른다:
  · **오독**  — 비슷한 문장이 있는데 글자가 틀림 (유사도 0.75~0.99)
  · **미수록** — 비슷한 것도 없음 (유사도 < 0.75)
"""
from __future__ import annotations
import json, re, sys, unicodedata, difflib
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402
from _corpus import load_elements                                 # noqa: E402
# 🔴 골든 경로를 박지 않는다 (2026-09-29) — 전엔 `corpus/dev-v3.jsonl`(앞 코퍼스 이름)이 박혀 있어
# 이 코퍼스에서는 한 번도 돌 수 없었다. `--golden` 으로 받는다 (gold_spans·gold_docs 를 가진 v3 형식)
# 🔴 **저장소 밖 절대경로를 박지 않는다** `[실측 2026-09-17]` — 앞 판은
# **저장소 밖의 다른 폴더**를 절대경로로 가리켰다. 배포본에 남의 폴더 구조가 실리고
# **다른 기계에서는 그냥 안 돈다.** 자리는 `corpus/README.md` 가 정본이다
# (vendor 경로는 `_corpus.vendor_raw()` 가 준다)

TAG = re.compile(r"<[^>]+>")
DASH = re.compile(r"[—–‒−‐\-·ㆍ・]")


def norm(s: str) -> str:
    s = TAG.sub(" ", s or "")
    s = unicodedata.normalize("NFKC", s)
    s = DASH.sub("", s)
    return re.sub(r"\s+", "", s)


def doc_text(doc_id: str) -> tuple[str, list[tuple[str, str]]]:
    """(정규화 전문, [(정규화 조각, 원본 조각)]) — 조각 단위로 유사도를 잰다.

    🔴 **대조 대상은 파싱 결과(element)** 다 (2026-09-29 정정). 전엔 공급자 원본(`corpus/vendor/*.ai_parse.json`)을
    읽었는데 합친 문서(`m2026-07`)는 vendor 파일이 없어 전문이 비고 **모든 span 이 미수록 0.00** 으로 찍혔다 —
    도구가 돌긴 하는데 거짓을 말하는 상태였다. 머리말이 말하는 "파싱 결과" 그대로 `_corpus.load_elements` 를 읽는다.
    """
    try:
        els = load_elements(doc_id)
    except FileNotFoundError as e:
        print(f"  ▲ 파싱본 없음: {doc_id} — 건너뛴다 ({e})")
        return "", []                       # 🔴 전엔 `continue` 가 루프 밖에 있어 SyntaxError 였다 (2026-09-29 실측)
    pieces = []
    for el in els:
        raw = str(el.text or el.table_html or "")
        if raw.strip():
            pieces.append((norm(raw), raw))
    return "".join(p for p, _ in pieces), pieces


def best_match(target: str, pieces) -> tuple[float, str]:
    """부재 span 과 가장 닮은 조각을 찾는다 — 오독인지 미수록인지 가르기 위해."""
    best = (0.0, "")
    for np_, raw in pieces:
        if len(np_) < len(target) * 0.4:
            continue
        # 긴 조각은 슬라이딩 윈도로 본다
        step = max(1, len(target) // 4)
        for i in range(0, max(1, len(np_) - len(target) + 1), step):
            win = np_[i:i + len(target) + 10]
            r = difflib.SequenceMatcher(None, target, win).ratio()
            if r > best[0]:
                best = (r, raw)
    return best


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="gold span 이 파싱 결과에 실재하는지 전수 대조")
    ap.add_argument("--golden", required=True, type=Path,
                    help="gold_spans·gold_docs 를 가진 골든 jsonl (예: corpus/golden/queries.jsonl)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.golden.open(encoding="utf-8") if l.strip()]
    cache: dict[str, tuple] = {}
    total = hit = misread = missing = 0
    findings = []

    for r in rows:
        for span in r.get("gold_spans", []):
            if not span.strip():
                continue
            total += 1
            docs = r.get("gold_docs") or []
            t = norm(span)
            found_in = None
            for d in docs:
                if d not in cache:
                    cache[d] = doc_text(d)
                full, _ = cache[d]
                if t and t in full:
                    found_in = d
                    break
            if found_in:
                hit += 1
                continue
            # 부재 — 오독인가 미수록인가
            bs, braw = 0.0, ""
            for d in docs:
                s, raw = best_match(t, cache[d][1])
                if s > bs:
                    bs, braw = s, raw
            kind = "오독" if bs >= 0.75 else "미수록"
            (globals().__setitem__('misread', 0))
            if kind == "오독": misread += 1
            else: missing += 1
            findings.append((r["id"], r["type"], docs, span, bs, braw, kind))

    print(f"\n{'='*78}")
    print(f"dev {len(rows)}문항 · gold_span {total}건")
    print(f"  ● 존재   {hit:>3}건  ({hit/total*100:.1f}%)")
    print(f"  ▲ 오독   {misread:>3}건  (닮은 문장은 있으나 글자가 틀림)")
    print(f"  ✗ 미수록 {missing:>3}건  (비슷한 것도 없음)")
    print(f"{'='*78}\n")

    for qid, typ, docs, span, score, near, kind in sorted(findings, key=lambda x: -x[4]):
        print(f"[{kind}] {qid} ({typ}) · {docs} · 유사도 {score:.2f}")
        print(f"   gold : {span[:110]}")
        print(f"   파싱 : {near[:110].strip()}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
