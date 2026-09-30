"""경계를 본문 요소에 붙인다 — 그리고 **붙었는지를 보고한다.**

**왜 유사도인가** — 북마크 제목이 본문에 글자 그대로 안 나온다.
이 코퍼스 실측: `전망의주요 전제`(공백 깨짐) · `3. 전망 의 리스크 평가`(자간 삽입).
RAGFlow `manual.py` 도 같은 이유로 bigram Jaccard 0.8 을 쓴다(oss-survey O-13 ②).

▲ **한국어에서 그 임계값이 맞는지는 이 프로젝트에서 재야 한다** — 조사가 붙으면
bigram 이 늘어 분모가 커진다. `MatchReport` 가 그걸 재기 위한 것이다.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rag.schema.element import ElementType, NormalizedElement
from rag.structure.base import DocumentStructure, NodeType, StructureNode


_HTML = re.compile(r"<[^>]{1,40}>")


def _norm(s: str) -> str:
    """비교용 정규화 — 공백·구두점 차이를 없앤다. 원문은 건드리지 않는다.

    ▲ **HTML 태그를 먼저 벗긴다.** 안 벗기면 `<u>제목</u>` 이 `u제목u` 가 되어
    bigram 이 오염된다 (실측: 유사도 0.769 로 미달했다).
    """
    s = _HTML.sub("", s or "")
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\s​]+", "", s)
    return re.sub(r"[·ㆍ・.,()\[\]<>「」『』:;]", "", s)


# ── ① 제목 접두사 — 북마크에만 붙고 본문에는 없다 (실측) ──────────────────
# 예: `BOX 1 비IT 수출의…` ↔ 본문 `비IT 수출의…` (유사도 0.789 로 미달했다)
#     `[Box 2] 최근 세계교역…` · `Ⅱ. 핵심이슈 - 경제안보…`
_PREFIX = re.compile(
    r"^\s*(?:"
    r"[\[\(<]?\s*(?:BOX|Box|box)\s*\d+\s*[\]\)>]?"      # BOX 1 · [Box 2]
    r"|[ⅠⅡⅢⅣⅤIVX]+\s*\.\s*[^-–—]*[-–—]"                    # Ⅱ. 핵심이슈 -
    r"|\d+\s*\.\s*"                                        # 3.
    r"|<부록\s*\d*>"
    r")\s*"
)


def strip_prefix(title: str) -> str:
    """접두사를 벗긴다. **원본과 둘 다 비교해 높은 쪽을 쓴다** — 벗기면 안 되는 경우가 있다."""
    out = _PREFIX.sub("", title or "", count=1).strip()
    return out or (title or "")


# ── ② 목차 줄 판정 — 후보에서 뺀다 ────────────────────────────────────
# 본문보다 목차가 먼저 걸리는 사고가 실측에서 다수였다:
#   `…평가 .......................... 50`  ← 이게 제목보다 먼저 매칭됐다
_DOTS = re.compile(r"[.·․‥…]{4,}")


def looks_like_toc(text: str) -> bool:
    """점선 리더가 있거나 점 비율이 높으면 목차로 본다."""
    t = text or ""
    if _DOTS.search(t):
        return True
    if len(t) >= 20 and (t.count(".") + t.count("·")) / len(t) > 0.25:
        return True
    return False


def bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())


def best_window(title: str, text: str, window_chars: int) -> float:
    """제목이 **요소 안 어디든** 있으면 인정한다.

    앞 n자만 보면 실패하는 사고가 실측에서 다수였다 —
    본문 한 요소가 `Ⅰ. 개요 및 전망\n1. 주요 항목 점검` 처럼 제목 둘을 묶어 온다.
    """
    if not title or not text:
        return 0.0
    if len(text) <= window_chars:
        return jaccard_bigram(title, text)
    best = 0.0
    step = max(1, len(title) // 3)
    span = max(len(title) + 6, window_chars)
    for i in range(0, len(text) - len(title) + 1, step):
        best = max(best, jaccard_bigram(title, text[i:i + span]))
    return best


def jaccard_bigram(a: str, b: str) -> float:
    """RAGFlow 와 같은 척도. 교집합 / max(|A|,|B|).

    ▲ 표준 Jaccard(합집합 분모)가 아니다 — 원본 구현이 max 를 쓴다.
    짧은 제목이 긴 본문 앞부분에 묻히지 않게 하려는 것으로 보인다.
    """
    A, B = bigrams(a), bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / max(len(A), len(B))


@dataclass
class MatchReport:
    """매칭 결과 — **임계값을 나중에 다시 고를 수 있도록 점수를 다 남긴다.**"""

    total_marks: int = 0
    matched: int = 0
    scores: list[float] = field(default_factory=list)
    unmatched_titles: list[str] = field(default_factory=list)
    # (제목, 최고점, 그 점수를 낸 본문 앞부분) — 임계값 조정용
    near_misses: list[tuple[str, float, str]] = field(default_factory=list)

    @property
    def match_rate(self) -> float:
        return self.matched / self.total_marks if self.total_marks else 0.0


class StructureResolver:
    """뼈대 + 요소 → 요소가 붙은 뼈대 (`element_ids` 채움 · direct membership).

    붙이는 규칙은 둘이다:
      1. 북마크 제목과 **닮은 요소**를 그 섹션의 시작으로 본다 (임계값 이상)
      2. 그 요소부터 다음 섹션 시작 전까지가 그 섹션이다
    """

    #: 제목 후보가 되는 요소 유형. 본문 문단은 제외한다 —
    #: 긴 문단 앞부분이 우연히 제목과 닮을 수 있다
    TITLE_TYPES = (ElementType.HEADING, ElementType.TABLE, ElementType.PARAGRAPH)

    def __init__(self, threshold: float = 0.8, window_chars: int = 40,
                 page_slack: int = 1, exclude_toc: bool = True) -> None:
        self.threshold = threshold
        self.window_chars = window_chars   # 비교 윈도 폭
        self.page_slack = page_slack       # 구조가 가리킨 **unit 순번** ±n 까지 후보 (쪽·슬라이드 무관 · 이름은 API 라 유지)
        self.exclude_toc = exclude_toc     # ② 목차 줄을 후보에서 뺀다

    def resolve(self, structure: DocumentStructure, elements: list[NormalizedElement]
                ) -> tuple[DocumentStructure, MatchReport]:
        marks = [n for n in structure.nodes if n.node_type is not NodeType.ROOT]
        rep = MatchReport(total_marks=len(marks))
        # 🔴 **정수 순번이 없는 포맷도 후보가 되어야 한다** `[실측 2026-09-17]`.
        # 전에는 `e.page_no` 로만 버킷을 나눠서, HTML·대화처럼 순번이 `None` 인 element 는
        # 어느 범위에도 안 잡혀 **매칭이 전부 실패**했다. 위치로 못 좁히면 제목으로만 좁힌다
        by_index: dict[int | None, list[NormalizedElement]] = {}
        for e in elements:
            by_index.setdefault(e.page_no, []).append(e)
        no_index = by_index.get(None, [])

        out: list[StructureNode] = [n for n in structure.nodes if n.node_type is NodeType.ROOT]
        for m in marks:
            t_raw = _norm(m.title or "")
            t_strip = _norm(strip_prefix(m.title or ""))
            best, best_el, best_raw = 0.0, None, ""
            pg0 = m.locator.index if m.locator else None
            if pg0 is None and not no_index:
                # 구조는 위치를 모르는데 element 는 안다 — 범위를 못 좁히니 **전부** 본다
                cands = [e for lst in by_index.values() for e in lst]
            else:
                cands = list(no_index)          # 순번 없는 것은 **항상** 후보다
                if pg0 is not None:
                    for pg in range(pg0 - self.page_slack, pg0 + self.page_slack + 1):
                        cands += by_index.get(pg, [])
            if True:
                for e in cands:
                    if e.element_type not in self.TITLE_TYPES:
                        continue
                    raw = e.text or ""
                    if self.exclude_toc and looks_like_toc(raw):
                        continue                          # ② 목차 줄은 후보가 아니다
                    body = _norm(raw)
                    body_strip = _norm(strip_prefix(raw))
                    # 접두사는 **양쪽 어디에도** 붙을 수 있다 (실측: 북마크 `향후 1년간…` ↔
                    # 본문 `BOX 3 향후 1년간…`). 2×2 조합에서 최고를 쓴다
                    s = max(best_window(t_raw, body, self.window_chars),
                            best_window(t_strip, body, self.window_chars),
                            best_window(t_raw, body_strip, self.window_chars),
                            best_window(t_strip, body_strip, self.window_chars))
                    if s > best:
                        best, best_el, best_raw = s, e, raw[:60]
            if best >= self.threshold and best_el is not None:
                rep.matched += 1
                rep.scores.append(best)
                out.append(m.model_copy(update={
                    "matched_element_id": best_el.element_id, "match_score": round(best, 4)}))
            else:
                rep.unmatched_titles.append(m.title)
                rep.near_misses.append((m.title, round(best, 4), best_raw))
                out.append(m)      # **버리지 않는다.** 못 붙였다는 사실을 남긴다
        return DocumentStructure(document_id=structure.document_id, nodes=out), rep


def assign_elements(structure: DocumentStructure,
                    elements: list[NormalizedElement]) -> DocumentStructure:
    """매칭된 노드들 사이로 요소를 나눠 담는다 — **direct membership** (D-018).

    규칙: 매칭된 노드의 시작 요소부터 **다음 매칭 노드 직전까지**가 그 노드의 것이다.
    어느 노드에도 안 속한 앞부분은 **ROOT 로 간다** — 버리지 않는다.

    ▲ 못 붙은 노드(`matched_element_id is None`)는 **요소를 못 받는다.**
    그게 매칭률 75% 가 뜻하는 것이고, 빈 노드로 남는다는 사실 자체가 기록이다.
    """
    order = {e.element_id: i for i, e in enumerate(elements)}
    root = next(n for n in structure.nodes if n.node_type is NodeType.ROOT)

    # 매칭된 노드를 본문 등장 순으로 세운다
    anchored = sorted(
        (n for n in structure.nodes if n.matched_element_id in order),
        key=lambda n: order[n.matched_element_id])

    owner: list[str] = [root.node_id] * len(elements)
    for i, n in enumerate(anchored):
        start = order[n.matched_element_id]
        end = order[anchored[i + 1].matched_element_id] if i + 1 < len(anchored) else len(elements)
        for j in range(start, end):
            owner[j] = n.node_id

    buckets: dict[str, list[str]] = {}
    for e, nid in zip(elements, owner):
        buckets.setdefault(nid, []).append(e.element_id)

    return DocumentStructure(
        document_id=structure.document_id,
        nodes=[n.model_copy(update={"element_ids": buckets.get(n.node_id, [])})
               for n in structure.nodes])
