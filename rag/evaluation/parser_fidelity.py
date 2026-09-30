"""**파서 충실도 계측기** — 사람이 원본을 보고 정의한 근거가 *현재 파싱본에서 해결되는가*.

🔴 **이 모듈은 사실만 돌려준다. 합격선을 갖지 않는다.**
`해결 5/6` 은 사실이고, *"5/6 이면 통과"* 는 **그 코퍼스의 기준**이다. 둘을 같은 층에 두면
한 코퍼스의 회귀 인수조건이 **모든 미래 코퍼스의 범용 규칙**으로 굳는다.
판정은 `rag/evaluation/parsing_qa.py` 의 게이트가 한다.

## 왜 생겼나 — `[09-21]`

구조 지표(페이지·element 수·빈칸 비율)로는 **이 코퍼스의 실제 파싱 실패를 못 잡는다.**
실측: 74건을 정정한 전/후로 `pages 5=5 · blocks 90=90 · empty 19=19 · tables 0=0`,
움직인 것은 글자 수 5%뿐이었다. **라벨이 틀린 표는 숫자가 맞아서 구조 검사를 전부 통과한다.**
잡히는 자리는 **원본 이미지에만 근거가 있는 충실도셋**이고, 그 계측기가
`golden_build` 안에 **CLI 와 섞여** 있었다. 그래서 게이트가 쓰려면 러너를 실행해
stdout 을 파싱해야 했는데 — 그건 audit 의 C1(스크립트가 라이브러리 자리에 있다)을
Parsing QA 에서 **다시 만드는 것**이다.

⇒ **새 알고리즘이 아니다.** `golden_build` 에 이미 있던 판정 코어를 **그대로 옮기고
반환값을 만들어준 것**이다. 판정 로직을 복제하지 않는다 — 두 벌이 되면 갈라진다.

## 쓰는 쪽 둘

    golden_build CLI   report = evaluate_parser_fidelity(...) → 화면 출력 + 골든셋 조립
    Parsing QA Gate    report = evaluate_parser_fidelity(...) → 판정만

▲ **stdlib 만 쓴다** — `golden_build` 가 독립 스크립트였던 성질을 깨지 않기 위해서다.
"""
from __future__ import annotations

import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable


def norm(s: str) -> str:
    """span 매칭 규약 v2 — 마크업 제거 · NFKC · 대시/가운뎃점 접기 · 공백 제거."""
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[―—–‐-]", "-", s)
    s = re.sub(r"[·∙•‧]", "·", s)
    return re.sub(r"\s+", "", s)


def norm_cells(s: str) -> str:
    """앵커 **값** 매칭용 정규화 — `norm()` 과 달리 **공백을 지우지 않는다.**

    왜 다른가 — 인용문은 파서마다 줄바꿈이 달라 공백을 지워야 한다. 그런데 표 값은
    공백을 지우면 `2.8 3.1` 이 `2.83.1` 로 붙어 **셀 경계가 사라진다.**"""
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[―—–‐-]", "-", s)
    s = re.sub(r"[·∙•‧]", "·", s)
    return re.sub(r"\s+", " ", s)


def has_value(text: str, v: str) -> bool:
    """값이 **숫자 경계에 맞춰** 들어 있나.

    ⚠️ 부분일치로 보면 `2.9` 가 `62.9` 안에서 걸린다 — 실제로 이 프로젝트에서
    `실업률 2.9` 앵커가 `고용률 62.9` 행에도 걸려 거짓 충돌을 냈다.
    앞뒤에 숫자·소수점·부호가 붙어 있으면 다른 수다."""
    return re.search(r"(?<![\d.\-])" + re.escape(v.strip()) + r"(?![\d.])",
                     norm_cells(text)) is not None


def load_units(d: pathlib.Path) -> list[dict]:
    out = []
    for f in (sorted(d.glob("*.jsonl")) if d.is_dir() else [d]):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                r["_n"] = norm(r.get("text") or "")
                out.append(r)
    return out


def table_rows(u: dict) -> list[tuple[str, list[str]]]:
    """표 element 를 (행 머리, 나머지 셀) 로 뜯는다. 구조화 파서만 이게 가능하다."""
    out = []
    for tr in (u.get("text") or "").split("</tr>"):
        cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)
        if cells:
            head = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", cells[0])).strip()
            if head:
                out.append((head, cells[1:]))
    return out


NOT_CHECKED = "\0not-checked"      # 검사 안 함 ≠ 통과. 조용히 넘어가면 그게 제일 위험하다


def same_place(u: dict, ev: dict) -> bool:
    """조각 `u` 가 근거 `ev` 가 가리키는 **자리**에 있나 — 위치 조인은 여기 한 곳이다 (P-064 · 3e).

    전에는 두 곳이 `str(u["page"]) == str(ev["page"])` 를 직접 했다. 쪽 없는 조각(HTML·MD)은
    `page=None` 이라 **어떤 근거와도 안 맞았다.** 규칙:

    - 근거에 쪽이 있으면 → **같은 unit · 같은 순번**. unit 이 없는 옛 행·옛 근거는 `page` 로 읽는다
      (골든 작성 도구의 `{"doc","page"}` 형식 · 3e 전 export — 3b `SourceLocator` 와 같은 규칙)
    - 근거에 쪽이 없으면 → **문서 수준**으로 넓힌다. 위치를 모르는 근거를 한 쪽에 묶지 않는다(P-064 ②)

    ▲ 골든 작성 도구(C)는 PDF 쪽 기반이다 — 지금 근거는 전부 쪽을 갖고, 결과는 전과 같다.
    """
    if u.get("doc_id") != ev.get("doc"):
        return False
    page = ev.get("page")
    if page is None:
        return True
    return (u.get("unit") or "page") == (ev.get("unit") or "page") and str(u.get("page")) == str(page)


def row_unique(units: list[dict], ev: dict) -> str | None:
    """앵커가 **그 행에만** 걸리나. 다른 행도 만족시키면 그 행 머리를 돌려준다.

    왜 재나 — 앵커는 페이지까지만 못 박는다. 표 전체가 한 청크면 라벨은 A행에서,
    값은 B행에서 와도 통과한다. 실측(study-rag): 값 1개면 41%만 유일, **3개면 100%**.
    구조화 파서(<table>)에서만 잴 수 있다 — 평문 레인에서는 건너뛴다."""
    label, vals = ev["label"], ev.get("values") or []
    checked = False
    for u in units:
        if not same_place(u, ev):
            continue
        rows = table_rows(u)
        checked = checked or bool(rows)   # 표 구조가 있어야 행을 가를 수 있다
        for head, cells in rows:
            if norm(label) in norm(head):
                continue                       # 라벨을 품은 행은 그 행 자신이다
            if all(any(has_value(c, v) for c in cells) for v in vals):
                return head
    return None if checked else NOT_CHECKED


def resolve(units: list[dict], ev: dict) -> tuple[list[dict], str]:
    """근거 하나가 코퍼스 어디에 있나. (맞은 조각들, 실패 사유) 를 돌려준다."""
    same = [u for u in units if same_place(u, ev)]
    if not same:
        # ▲ `context/citation.py` 를 import 하지 않는다 — 이 파일은 stdlib 만 쓴다(머리말). 같은 규칙을
        # 여기서만 짧게: 쪽이면 전과 같은 `p.N`, 다른 unit 이면 이름을 밝힌다, 없으면 문서 전체
        unit, page = ev.get("unit") or "page", ev.get("page")
        where = "(문서 전체)" if page is None else f"p.{page}" if unit == "page" else f"{unit} {page}"
        return [], f'{ev["doc"]} {where} 에 조각이 없다'
    if "quote" in ev:
        hit = [u for u in same if norm(ev["quote"]) in u["_n"]]
        return hit, "" if hit else "인용문이 그 페이지에 없다"
    label, vals = ev["label"], ev.get("values") or []
    hit = [u for u in same
           if norm(label) in u["_n"] and all(has_value(u.get("text") or "", v) for v in vals)]
    return hit, "" if hit else "라벨과 값이 같은 조각 안에 없다"


# ── 반환 형태 ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EvidenceResolution:
    """근거 **하나**가 현재 파싱본 어디에 걸렸나. 판정이 아니라 **관측**이다."""

    item_id: str
    evidence: dict
    hits: tuple[dict, ...]
    why: str                      # 실패 사유. 성공이면 ""
    #: True 유일 · False 다른 행도 만족(충돌) · None **안 쟀다**(평문 레인)
    row_unique: bool | None = None
    collides_with: str | None = None
    #: 값에 섞인 괄호 — 파서 표기라 이식성을 깬다
    bracketed: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return bool(self.hits)

    @property
    def n_hits(self) -> int:
        return len(self.hits)


@dataclass(frozen=True)
class ParserFidelityReport:
    """관측의 모음. 🔴 **합격선이 없다** — 이 클래스에 임계값을 넣지 않는다."""

    total: int
    resolutions: tuple[EvidenceResolution, ...]
    max_ambiguity: int

    @property
    def resolved(self) -> int:
        return sum(1 for r in self.resolutions if r.ok)

    @property
    def unresolved(self) -> tuple[EvidenceResolution, ...]:
        return tuple(r for r in self.resolutions if not r.ok)

    @property
    def ambiguous(self) -> tuple[EvidenceResolution, ...]:
        """한 앵커가 너무 많은 조각에 걸린다 — 계측기가 헐거워진다."""
        return tuple(r for r in self.resolutions if r.ok and r.n_hits > self.max_ambiguity)

    @property
    def row_collisions(self) -> tuple[EvidenceResolution, ...]:
        return tuple(r for r in self.resolutions if r.row_unique is False)

    @property
    def unchecked(self) -> tuple[EvidenceResolution, ...]:
        """🔴 **통과가 아니라 안 잰 것이다.** 이 둘을 섞으면 게이트가 거짓말을 한다."""
        return tuple(r for r in self.resolutions
                     if r.row_unique is None and "label" in r.evidence and r.ok)

    @property
    def bracketed(self) -> tuple[EvidenceResolution, ...]:
        return tuple(r for r in self.resolutions if r.bracketed)

    def by_item(self) -> dict[str, list[EvidenceResolution]]:
        out: dict[str, list[EvidenceResolution]] = {}
        for r in self.resolutions:
            out.setdefault(r.item_id, []).append(r)
        return out


_BRACKET = re.compile(r"[\[\](){}]")


def evaluate_parser_fidelity(items: Iterable[dict], units: list[dict], *,
                             max_ambiguity: int) -> ParserFidelityReport:
    """충실도셋을 현재 파싱본에 대고 재다. **고치지 않고 관측만 한다.**

    `max_ambiguity` 에 기본값을 두지 않는다 — 호출자가 밝힌다.
    """
    res: list[EvidenceResolution] = []
    total = 0
    for it in items:
        for ev in it.get("evidence") or []:
            total += 1
            hit, why = resolve(units, ev)
            row_unique: bool | None = None
            collides: str | None = None
            brk: tuple[str, ...] = ()
            if hit and "label" in ev:
                brk = tuple(v for v in (ev.get("values") or []) if _BRACKET.search(v))
                other = row_unique_of(units, ev)
                if other == NOT_CHECKED:
                    row_unique = None
                else:
                    row_unique = other is None
                    collides = other
            res.append(EvidenceResolution(
                item_id=it["id"], evidence=ev, hits=tuple(hit), why=why,
                row_unique=row_unique, collides_with=collides, bracketed=brk))
    return ParserFidelityReport(total=total, resolutions=tuple(res),
                                max_ambiguity=max_ambiguity)


#: `row_unique` 는 위에서 옮겨온 이름이라 그대로 두고, 공개 이름을 따로 둔다 —
#: 반환이 *"충돌한 행 머리"* 라 이름만 보면 bool 로 읽힌다
row_unique_of = row_unique
