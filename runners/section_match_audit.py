"""축 ① 검증 — 문서 구조를 본문에 붙일 수 있나. 유사도 임계값이 한국어에서 되나.

**이게 안 되면 `flow` 전략 설계가 달라진다.** 그래서 청커보다 먼저 쟀다.
색인도 임베딩도 필요 없다 — 파싱본(`corpus/parsed/`)만 쓴다. 원본을 다시 열지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _corpus import documents, load_elements, load_structure
from rag.structure.resolver import StructureResolver

THRESHOLDS = [0.9, 0.8, 0.7, 0.6, 0.5]

#: 🔴 **분모가 0 이면 비율을 만들지 않는다** `[실측 2026-09-18]`
#: 이 러너는 `total_marks == 0` 에서 `ZeroDivisionError` 로 죽었고(합계 줄),
#: 문서별 줄은 더 나빴다 — **`0%` 라고 찍었다.** 둘은 완전히 다른 말이다:
#:   `0%`        붙일 표지가 있었는데 하나도 못 붙였다  → 매칭 로직을 고친다
#:   안 쟀다     붙일 표지가 **애초에 0개**다            → outline 을 먼저 만든다 (§3)
#: §1 의 `CorpusProfile` 은 이미 **분모 없는 비율을 계약으로 거부**한다. 같은 규율이다.
NOT_MEASURED = "     ·"


def pct(matched: int, total: int) -> str:
    """비율 한 칸. **분모가 0 이면 `·`** — 0% 로 뭉개지 않는다."""
    return NOT_MEASURED if total == 0 else f"{matched / total * 100:>6.0f}%"


def main() -> None:
    print(f"{'doc':<9} {'노드':>6} {'요소':>6} " + " ".join(f"{t:>7}" for t in THRESHOLDS))
    print("-" * 62)
    agg = {t: [0, 0] for t in THRESHOLDS}
    near_all = []
    unmeasured = []
    for doc in documents():
        struct = load_structure(doc)
        els = load_elements(doc)
        rates = []
        marks = 0
        for t in THRESHOLDS:
            _, rep = StructureResolver(threshold=t).resolve(struct, els)
            rates.append(pct(rep.matched, rep.total_marks))
            marks = rep.total_marks
            agg[t][0] += rep.matched
            agg[t][1] += rep.total_marks
            if t == 0.8:
                near_all += [(doc, *n) for n in rep.near_misses]
        if marks == 0:
            unmeasured.append(doc)
        print(f"{doc:<9} {len(struct.nodes) - 1:>6} {len(els):>6} " + " ".join(rates))
    print("-" * 62)
    print(f"{'전체':<9} {agg[0.8][1]:>6} {'':>6} " +
          " ".join(pct(agg[t][0], agg[t][1]) for t in THRESHOLDS))

    # 🔴 **`·` 를 조용히 내보내지 않는다** — 화면에 점만 찍히면 "통과" 로 읽힌다.
    # 이 게이트는 **안 쟀으면 통과가 아니다** (`./run.sh parts` 의 `?` 와 같은 뜻)
    if unmeasured:
        print(f"\n  ? **안 쟀다 — 통과가 아니다.** 붙일 표지(구조 노드)가 0 인 문서 "
              f"{len(unmeasured)}개: {', '.join(unmeasured)}")
        print("     ▲ 원인은 매칭이 아니라 **outline 부재**다 — 이미지엔 북마크가 없다.")
        print("     ⇒ 이 게이트는 §3(섹션 경로)이 서기 전까지 판정할 수 없다. 같은 뿌리다.")

    print("\n── 임계값 0.8 에서 못 붙은 것 (최고점 순) ──")
    if not near_all:
        print("  (없음 — 붙일 표지가 0 이면 '못 붙은 것' 도 0 이다. 성공이 아니다)")
    for doc, title, score, head in sorted(near_all, key=lambda x: -x[2])[:12]:
        print(f"  [{doc}] {score:.3f}  '{title[:36]}'")
        print(f"           ↔ '{head[:60].strip()}'")


if __name__ == "__main__":
    main()
