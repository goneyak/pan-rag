"""Databricks 파서 오독 전수 조사 — 글자 단위 치환만 골라낸다.

**기준은 pypdf 텍스트층**이다. PDF 에 박힌 글자 그대로라서(G-01 에서 확인) OCR 오독의 대조군이 된다.

**읽기 순서 차이를 오독으로 세지 않는다.** 앞선 판(최장 연속 일치)은 요소 분할과 쪽 전체 텍스트의
순서 차이를 전부 불일치로 잡아 3.9% 를 냈는데, 표본을 보니 대부분 순서 문제였다.
그래서 정렬 후 **replace 연산 중 양쪽이 3글자 이하인 것**만 오독 후보로 센다.

한계 — ① 차트 안 글자(`figure`)는 pypdf 가 못 뽑아 **대조군이 없다.** 별도 집계도 불가
       ② 3글자 초과 치환은 놓친다 (구절 통째 오독)
       ③ pypdf 자체가 틀린 경우는 걸러내지 못한다
"""
from __future__ import annotations
import json, re, unicodedata, difflib, collections
from pathlib import Path
from pypdf import PdfReader

from _boot import ROOT                                            # noqa: F401,E402
from _corpus import documents, source_doc, vendor_raw             # noqa: E402
# 🔴 **저장소 밖 절대경로를 박지 않는다** `[실측 2026-09-17]` — 앞 판은
# **저장소 밖의 다른 폴더**를 절대경로로 가리켰다. 배포본에 남의 폴더 구조가 실리고
# **다른 기계에서는 그냥 안 돈다.** 자리는 `corpus/README.md` 가 정본이다
# (vendor 경로는 `_corpus.vendor_raw()` 가 준다)
TAG = re.compile(r"<[^>]+>")
TEXTY = {"text", "section_header", "footnote", "caption", "title"}
HANGUL = re.compile(r"[가-힣]")


def norm(s: str) -> str:
    s = TAG.sub(" ", s or "")
    return re.sub(r"[\s​]+", "", unicodedata.normalize("NFKC", s))


def misreads(elem: str, page: str):
    """정렬 후 짧은 replace 만 오독 후보로 돌려준다. 양옆 문맥이 붙어 있어야 인정."""
    sm = difflib.SequenceMatcher(None, elem, page, autojunk=False)
    out = []
    ops = sm.get_opcodes()
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag != "replace":
            continue
        a, b = elem[i1:i2], page[j1:j2]
        if not (1 <= len(a) <= 3 and 1 <= len(b) <= 3):
            continue
        if not (HANGUL.search(a) or HANGUL.search(b)):
            continue                      # 숫자·기호 치환은 제외 (순서 차이가 많다)
        # 양옆이 각각 4글자 이상 동일해야 진짜 치환으로 본다
        prev_ok = k > 0 and ops[k-1][0] == "equal" and ops[k-1][2] - ops[k-1][1] >= 4
        next_ok = k+1 < len(ops) and ops[k+1][0] == "equal" and ops[k+1][2] - ops[k+1][1] >= 4
        if prev_ok and next_ok:
            ctx = elem[max(0, i1-12):i2+12]
            out.append((a, b, ctx))
    return out


rows, tot = [], collections.Counter()
found = []
# 🔴 **건너뛴 것을 세서 판정에 싣는다** `[실측 2026-09-18]` — 앞 판은 건너뛰기를
# stderr 로 흘리고 표에는 `판정대상 0 · 오독 0` 을 찍었다. 화면만 보면 **깨끗해 보인다.**
# *"안 쟀다"* 와 *"재서 0건"* 은 완전히 다른 말이다 (`./run.sh parts` 의 `?` 와 같은 뜻)
skipped: list[tuple[str, str]] = []
for doc_id in documents():
    src = source_doc(doc_id)
    if not src:
        # 합친 문서는 원본이 **한 파일이 아니다** — 조각 원본이 여럿이다
        skipped.append((doc_id, "원본 파일이 없다 (합친 문서이거나 `corpus/docs/` 에 없다)"))
        continue
    if src.suffix.lower() != ".pdf":
        # 🔴 **이 게이트는 원본의 텍스트 층을 대조군으로 쓴다.** 이미지엔 그게 없다 —
        # 그래서 이미지 코퍼스에서는 **원리적으로 판정 불가**다. 0% 로 찍으면 거짓이다
        skipped.append((doc_id, f"원본이 PDF 가 아니다 ({src.suffix}) — 대조할 텍스트 층이 없다"))
        continue
    pages = [norm(p.extract_text() or "") for p in PdfReader(str(src)).pages]
    raw = vendor_raw(doc_id)
    if raw is None:
        skipped.append((doc_id, "공급자 원본(ai_parse JSON)이 없다"))
        continue
    els = json.loads(raw.read_text(encoding="utf-8"))["document"]["elements"]
    c = collections.Counter()
    for e in els:
        if e["type"] not in TEXTY:
            c["대상아님"] += 1; continue
        s = norm(str(e.get("content") or ""))
        if len(s) < 12:
            c["짧음제외"] += 1; continue
        pg = e["bbox"][0]["page_id"]
        base = pages[pg] if pg < len(pages) else ""
        if not base:
            c["대조군없음"] += 1; continue
        c["판정"] += 1
        if s in base:
            continue
        m = misreads(s, base)
        if m:
            c["오독요소"] += 1
            for a, b, ctx in m:
                found.append((doc_id, pg + 1, a, b, ctx))
    rows.append((doc_id, c)); tot.update(c)

print(f"\n{'doc':<9} {'판정대상':>8} {'오독 있는 요소':>13} {'오독 건수':>9}")
print("-" * 45)
per = collections.Counter(d for d, *_ in found)
for doc_id, c in rows:
    print(f"{doc_id:<9} {c['판정']:>8} {c['오독요소']:>13} {per[doc_id]:>9}")
print("-" * 45)
print(f"{'합계':<9} {tot['판정']:>8} {tot['오독요소']:>13} {len(found):>9}")

if skipped:
    print(f"\n  ? **안 쟀다 — 통과가 아니다.** 건너뛴 문서 {len(skipped)}개:")
    for doc_id, why in skipped:
        print(f"     [{doc_id}] {why}")
if not tot['판정']:
    print("\n  ? **판정 대상이 0 이다 — '오독 0건' 이 아니다.** 이 게이트는 원본의 "
          "텍스트 층을 대조군으로 쓴다.\n     ▲ 이미지 코퍼스에는 그것이 없다 ⇒ "
          "다른 근거(사람·다른 VLM)로 재야 한다. RUNBOOK §2 의 *\"파싱본은 원본이 아니다\"* 가 "
          "여기서 걸린다.")
if tot['판정']:
    print(f"\n요소 기준 오독률 {tot['오독요소']/tot['판정']*100:.2f}%  "
          f"(대조군 없음 {tot['대조군없음']} · 짧음 제외 {tot['짧음제외']} · figure 등 대상 아님 {tot['대상아님']})")

print("\n── 오독 전수 ──")
for d, pg, a, b, ctx in found:
    print(f"  [{d} p{pg}]  '{a}' → 원본 '{b}'      …{ctx}…")
