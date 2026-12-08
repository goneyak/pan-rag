"""검색을 **case 단위로** 채점한다. 총점이 아니라 실패 유형 분해가 목적이다.

세 책임 중 여기는 *채점*이다 — 검색기를 모른다. `search_fn` 을 주입받고, 돌려받은
hit 목록을 골든셋의 `gold_evidence` 와 대조할 뿐이다. 그래서 dense·BM25·hybrid·reranker
어느 구성이든 같은 채점기로 잰다.

**총점을 주 판정에 쓰지 않는다** (D-026 · framework ⑦):

    aggregate metrics are descriptive, not sufficient for recipe adoption

Recipe 채택은 case 단위 증거 · paired fix/regression · 식별된 실패 유형으로 한다.
`compare.py` 가 그 층이고, 여기는 그 입력을 만든다.

🔴 **`not_in_index` 를 `retrieval_miss` 와 반드시 가른다.** 둘을 뭉개면
**파서·청킹 결함을 검색 탓으로 읽는다** — 이 프로젝트에서 가장 비싼 오진이다.
`[실측 2026-09-15]` 임베딩 한도를 넘어 색인에서 빠진 청크가 13건 있고
(`index/R2-*/excluded.jsonl`), 그중 2건이 gold 를 품는다.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Callable, Sequence

from pydantic import Field

from rag.schema.case import GoldEvidence, GoldenCase, MatchMode
from rag.schema.document import FacetedModel, StrictModel


EVALUATOR_VERSION = "row-document-v2"


class FailureStage(str, Enum):
    """**어느 층에서 실패했나.** 범용이다 — 코퍼스별 세부 원인은 `diagnostic_tags` 로.

    순서가 곧 진단 순서다. 위쪽이 참이면 아래는 판정할 수 없다 —
    색인에 없는 것을 "검색이 못 찾았다" 고 말할 수 없다.
    """

    NOT_IN_INDEX = "not_in_index"              # gold 가 색인에 없다 — **파싱·청킹 문제**
    RETRIEVAL_MISS = "retrieval_miss"          # 색인엔 있는데 top-k 에 없다 — 검색 문제
    RETRIEVAL_LOW_RANK = "retrieval_low_rank"  # top-k 안이지만 순위가 낮다
    WRONG_VERSION = "wrong_version"            # 다른 판본을 물어왔다
    WRONG_DOCUMENT = "wrong_document"          # 다른 문서를 물어왔다
    EVIDENCE_CORRUPTION = "evidence_corruption"  # 청크엔 있는데 오독 등으로 매칭 실패


class Hit(FacetedModel):
    """검색기가 돌려준 한 건. **검색기 종류를 모른다.**

    🔴 **`FacetedModel` 을 물려받는다** `[2026-09-17]` — P-011 의 축 일반화가
    여기까지 안 와 있었다. 러너는 이미 `facets` 를 넘기는데 `Hit` 은
    `edition` 만 알아서 **`extra_forbidden` 으로 터졌다.** 축이 `edition` 이 아닌
    코퍼스에서는 이 층이 통째로 막힌다.
    ▲ `edition` 은 `FacetedModel` 이 `facets["edition"]` 과 양방향 동기화한다 —
    기존 호출부가 안 깨진다.
    """

    rank: int                                  # 1-based
    chunk_id: str
    content: str
    # ▲ `FacetedModel` 은 `facets` 와 동기화 로직만 준다 — **별명 필드는 서브클래스가
    # 선언한다.** 처음엔 이걸 빼버려서 `edition` 이 extra 로 튕겼다
    edition: str | None = None
    document_id: str | None = None
    score: float | None = None
    lane: str | None = None                    # 처리 레인. gold 의 modality 와 **다른 축**이다


class EvidenceHit(StrictModel):
    """어느 근거를 **무엇으로** 맞췄나. `matched_by` 가 없으면 rank 만으로는 의미를 못 읽는다."""

    evidence_id: str
    rank: int
    chunk_id: str
    matched_by: str                            # "span" | "anchor"
    modality: str                              # gold 쪽 양식
    hit_lane: str | None = None                # 검색된 청크의 레인 — modality 와 대조하면 lane 진단이 된다


class CaseResult(StrictModel):
    """**source of truth 는 이 층이다.** 집계는 여기서 파생된다."""

    case_id: str
    type: str
    evaluator_version: str | None = None  # None denotes an unversioned record.
    population_policy: str | None = None
    candidate_ids_sha256: str | None = None
    status: str                                # "pass" | "fail"
    first_relevant_rank: int | None = None
    hit_at: dict[str, bool] = Field(default_factory=dict)      # "1"·"3"·"5"·"10"

    # 🔴 **`hit_at` 과 다른 것을 잰다** (D-030 ③). `hit_at` 은 *첫 근거 하나*가 들어왔나고,
    # 이쪽은 *근거 집합의 몇 할*이 들어왔나다 — 표준 IR 의 Recall@k.
    # 없으면 `intent` 가 "네 호를 모두 회수해야 성립(doc-hit all)" 인 문항에서
    # **2건 회수 → 4건 회수 개선이 지표에 안 나타난다.** 실패 17건 중 6건이 여기 걸린다
    recall_at: dict[str, float] = Field(default_factory=dict)  # k → 회수 근거 / gold_count

    matched: list[EvidenceHit] = Field(default_factory=list)
    gold_count: int = 0
    failure_stage: FailureStage | None = None
    diagnostic_tags: list[str] = Field(default_factory=list)   # corpus-specific 자유 태그
    note: str | None = None


class RunResult(StrictModel):
    cases: list[CaseResult] = Field(default_factory=list)
    top_k: int = 10

    # ── 골든셋 판 — RUNBOOK §6 게이트 ───────────────────────────────────
    # 🔴 *"런 결과에 골든셋 판을 싣는다. 없으면 어느 run 끼리 비교 가능한지 알 수 없다."*
    # `LoadResult` 가 계산한 것을 그대로 옮긴다 — 여기서 다시 정하지 않는다
    golden_hash: str | None = None
    golden_version: str | None = None
    allowances: list[str] = Field(default_factory=list)        # loader 가 넘긴 것 — 결과에 같이 나간다

    # ── 코퍼스 스냅샷 — RUNBOOK §0 게이트 ────────────────────────────────
    # 🔴 *"런 결과에 스냅샷 id 가 실린다."* 골든셋 판과 **같은 이유**다 —
    # 골든셋이 같아도 **코퍼스가 바뀌면 비교가 무효**다. 둘 다 있어야 비교 가능 범위가 정해진다.
    # `corpus/snapshot.json` 이 계산한 것을 그대로 옮긴다 — 여기서 다시 정하지 않는다
    source_snapshot_id: str | None = None
    corpus_version: str | None = None

    def summary(self) -> dict[str, Any]:
        """**기술통계다.** 채택 근거로 쓰지 않는다."""
        n = len(self.cases)
        if not n:
            return {}
        passed = [c for c in self.cases if c.status == "pass"]
        ranks = [c.first_relevant_rank for c in self.cases if c.first_relevant_rank]

        # 🔴 **모집단을 말하지 않는 비율은 거짓이다** `[실측 2026-09-17]`.
        # 이 모듈은 첫 줄부터 *"`not_in_index` 를 `retrieval_miss` 와 반드시 가른다 —
        # 뭉개면 파서·청킹 결함을 검색 탓으로 읽는다"* 고 적어뒀는데,
        # **아래 비율 지표들이 정확히 그것을 하고 있었다** — 분모 `n` 에
        # *검색기가 애초에 통과할 수 없는 케이스*가 섞여 있다.
        # ▲ **기존 키는 정의를 안 바꾼다** (D-030 되돌릴 조건) — 과거 런과 비교가 깨진다.
        # 대신 **모집단을 명시하고** 재현 가능한 케이스만의 값을 `scorable` 로 병기한다
        scorable = [c for c in self.cases if c.failure_stage is not FailureStage.NOT_IN_INDEX]
        ns = len(scorable)
        return {
            "cases": n,
            "passed": len(passed),
            "population": {
                "cases": n,
                "not_in_index": n - ns,
                "scorable": ns,
                "note": "아래 비율 지표의 분모는 `cases` 다 — `not_in_index` 를 포함한다. "
                        "그건 **색인에 없는 것을 검색이 못 찾았다고 세는 것**이라 "
                        "재현 가능한 모집단의 값은 `scorable` 에 따로 있다",
            },
            "scorable": _rates(scorable),
            **{f"hit@{k}": sum(1 for c in self.cases if c.hit_at.get(k)) for k in ("1", "3", "5", "10")},
            "mrr": round(sum(1 / r for r in ranks) / n, 4) if ranks else 0.0,

            # ▲ **`hit@k` 를 지우지 않고 병기한다** (D-030 되돌릴 조건).
            # 지표를 조용히 갈아끼우면 과거 런과 어느 정의로 비교하는지 알 수 없게 된다.
            #   recall@k — 케이스별 회수율의 **평균**(macro). 부분 개선이 여기 잡힌다
            #   all@k    — 근거를 **전부** 회수한 케이스 수. `doc-hit all` 유형의 진짜 성패
            **{f"recall@{k}": round(sum(c.recall_at.get(k, 0.0) for c in self.cases) / n, 4)
               for k in ("1", "3", "5", "10")},
            **{f"all@{k}": sum(1 for c in self.cases if c.recall_at.get(k, 0.0) >= 1.0)
               for k in ("1", "3", "5", "10")},
            "failure": {s.value: sum(1 for c in self.cases if c.failure_stage is s)
                        for s in FailureStage
                        if any(c.failure_stage is s for c in self.cases)},
        }



def _rates(cases: list["CaseResult"]) -> dict[str, Any]:
    """재현 가능한 모집단의 비율 지표. **분모가 0이면 숫자를 만들지 않는다** —
    0.0 을 내면 *"전부 실패"* 와 *"잴 케이스가 없다"* 가 구분되지 않는다.
    """
    n = len(cases)
    if not n:
        return {"cases": 0, "note": "잴 케이스가 없다 — 비율을 만들지 않는다"}
    ranks = [c.first_relevant_rank for c in cases if c.first_relevant_rank]
    return {
        "cases": n,
        "mrr": round(sum(1 / r for r in ranks) / n, 4) if ranks else 0.0,
        **{f"recall@{k}": round(sum(c.recall_at.get(k, 0.0) for c in cases) / n, 4)
           for k in ("1", "3", "5", "10")},
        **{f"all@{k}": sum(1 for c in cases if c.recall_at.get(k, 0.0) >= 1.0)
           for k in ("1", "3", "5", "10")},
    }


# ── 매칭 ────────────────────────────────────────────────────────────────────
def _norm(s: str | None) -> str:
    """공백 제거. 파서가 띄어쓰기를 잃거나 더하기 때문에 공백을 세면 기준이 흔들린다(G-01)."""
    return re.sub(r"\s+", "", s or "")


def _grams(span: str, size: int = 8, step: int = 4) -> list[str]:
    """gold_span 을 조각내 부분 일치를 본다. **청크 경계에 걸려도 잡으려는 것**이다."""
    s = _norm(span)
    return [s[i:i + size] for i in range(0, max(1, len(s) - size + 1), step)] or [s]


def _norm_rows(s: str | None) -> str:
    """수치 매칭용 정규화 — **행 안 공백은 접고, 줄바꿈은 행 경계로 남긴다.**

    🔴 C-13 `[2026-09-22 실측, 두 번째 코퍼스]` — `_norm` 은 줄바꿈까지 지운다. 표 청크는 행을
    `\n` 으로 가르므로 행 끝 값이 다음 행 첫 숫자와 붙는다: `…| 20` + `\n1억…` → `201억…` →
    값 `20` 이 숫자 경계 검사에서 떨어졌다. 검색기는 그 표를 1위로 가져왔는데 `not_in_index` 로 찍혔다.
    줄바꿈은 파서의 띄어쓰기 잡음(G-01)이 아니라 **직렬화가 만든 구조 경계**다.
    ▲ 행 안 공백은 **여전히 접는다** — 경계로 올리면 `1 700` 의 `700` 이 새로 걸린다(G-01 이 막던 것).
    span 은 이 함수를 쓰지 않는다 — 줄바꿈을 넘어서도 맞아야 한다. anchor 는 행 안에서만 맞춘다."""
    return "\n".join(re.sub(r"\s+", "", line) for line in (s or "").splitlines())


def _num_in(value: str, text: str) -> bool:
    """수치를 **숫자 경계로** 찾는다.

    `[실측 2026-09-15]` 부분 문자열로 보면 `15` 가 `2015년` 에 걸린다.
    그 규칙으로 재면 anchor 하나가 최대 **28개 청크**에 매칭돼 변별력이 사라졌다.

    뒤 경계는 **소수의 머리도 막는다** `[2026-09-30 · C-14 · 리뷰 R04]` — 전엔 `62` 가 `62.9` 에
    걸렸다(뒤 경계가 `.` 뒤 숫자를 안 봤다). 문장 끝 마침표(`62.`)는 여전히 경계다.
    ▲ `62` ↔ `62.0` 도 다른 값으로 본다 — 표기 정규화는 여기서 하지 않는다.
    """
    v = _norm(value)
    if not v:
        return False
    return re.search(r"(?<![\d.,\-−])" + re.escape(v) + r"(?![\d,]*\d)(?!\.\d)", text) is not None


def match_evidence(e: GoldEvidence, chunk_text: str) -> str | None:
    """이 청크가 이 근거를 담고 있나. 담고 있으면 **무엇으로 맞췄는지**를 돌려준다.

    Anchor label and all values must occur on a single serialized row.
    Newlines delimit rows; whitespace within a row is normalized.
    This is not cell-coordinate or semantic verification.
    """
    t = _norm(chunk_text)
    rows = _norm_rows(chunk_text).splitlines()
    by_span = bool(e.evidence_text) and any(g in t for g in _grams(e.evidence_text))
    by_anchor = any(
        a.values and _norm(a.label) in row and all(_num_in(v, row) for v in a.values)
        for a in e.anchors for row in rows)

    if e.match_policy is MatchMode.SPAN:
        return "span" if by_span else None
    if e.match_policy is MatchMode.ANCHOR:
        return "anchor" if by_anchor else None
    if e.match_policy is MatchMode.SPAN_AND_ANCHOR:
        return "span_and_anchor" if (by_span and by_anchor) else None
    # SPAN_OR_ANCHOR — 관대한 쪽으로 자동 선택된다. **무엇으로 맞췄는지 반드시 남긴다**
    return "span" if by_span else ("anchor" if by_anchor else None)


# ── 채점 ────────────────────────────────────────────────────────────────────
def evidence_identity_matches(e: GoldEvidence, *, document_id: str | None,
                              edition: str | None) -> bool:
    """Missing identity cannot establish relevance."""
    return bool(document_id and document_id == e.source_document_id
                and (not e.edition or edition == e.edition))


def score_case(
    case: GoldenCase,
    hits: Sequence[Hit],
    *,
    top_k: int = 10,
    pass_at: int = 5,
    in_index: Callable[[GoldEvidence], bool] | None = None,
) -> CaseResult:
    """한 문항을 채점한다.

    Args:
        pass_at: 이 순위 안에 gold 가 들면 pass. **기본 5** — 실무에서 사람이 보는 범위다.
        in_index: 근거가 색인에 **존재하는지** 답하는 함수. 주면 `not_in_index` 를 가른다.
            안 주면 색인 부재와 검색 실패가 뭉개진다 — 그 경우 `note` 에 남긴다.
    """
    res = CaseResult(case_id=case.case_id, type=case.type, status="fail",
                     evaluator_version=EVALUATOR_VERSION,
                     gold_count=len(case.gold_evidence),
                     diagnostic_tags=list(case.diagnostic_tags))

    # 답이 없는 것이 정답인 문항은 검색 성패로 채점하지 않는다.
    # `[실측]` 이 코퍼스의 `no_answer` 는 둘로 갈린다 — 근거가 아예 없는 것과
    # "없음" 을 입증할 근거가 있는 것. 뒤쪽은 gold_evidence 가 있어 아래 경로를 탄다
    if not case.gold_evidence:
        res.status = "skipped"
        res.note = "answerable=False · 근거 없음이 정답이라 검색 성패로 채점하지 않는다"
        return res

    for h in hits[:top_k]:
        for e in case.gold_evidence:
            if not evidence_identity_matches(e, document_id=h.document_id, edition=h.edition):
                continue
            by = match_evidence(e, h.content)
            if by and not any(m.evidence_id == e.evidence_id for m in res.matched):
                res.matched.append(EvidenceHit(evidence_id=e.evidence_id, rank=h.rank,
                                               chunk_id=h.chunk_id, matched_by=by,
                                               modality=e.modality, hit_lane=h.lane))

    # 🔴 매칭 여부와 **무관하게** 낸다 — 0.0 도 값이다. 안 내면 "안 쟀다" 와 구별이 안 된다
    res.recall_at = {
        k: (len({m.evidence_id for m in res.matched if m.rank <= int(k)}) / res.gold_count
            if res.gold_count else 0.0)
        for k in ("1", "3", "5", "10")}

    if res.matched:
        res.first_relevant_rank = min(m.rank for m in res.matched)
        res.hit_at = {k: res.first_relevant_rank <= int(k) for k in ("1", "3", "5", "10")}
        if res.first_relevant_rank <= pass_at:
            res.status = "pass"
        else:
            res.failure_stage = FailureStage.RETRIEVAL_LOW_RANK
        return res

    # ── 못 찾았다. **어느 층의 실패인가**를 가른다 ──────────────────────────
    res.hit_at = {k: False for k in ("1", "3", "5", "10")}
    if in_index is not None:
        if not any(in_index(e) for e in case.gold_evidence):
            res.failure_stage = FailureStage.NOT_IN_INDEX
            res.note = "gold 가 색인에 없다 — 검색이 아니라 파싱·청킹 문제다"
            return res
    else:
        res.note = "in_index 를 안 줬다 — 색인 부재와 검색 실패를 **못 가른다**"

    # Compare identity against the same gold evidence whose text matched.
    for h in hits[:top_k]:
        for e in case.gold_evidence:
            if not match_evidence(e, h.content):
                continue
            if e.edition and h.edition and e.edition != h.edition:
                res.failure_stage = FailureStage.WRONG_VERSION
                res.note = "Matching text belongs to a different edition."
                return res
            if h.document_id and h.document_id != e.source_document_id:
                res.failure_stage = FailureStage.WRONG_DOCUMENT
                res.note = "Matching text belongs to a different source document."
                return res
            if not h.document_id or (e.edition and not h.edition):
                res.note = "Matching text lacks required source identity; not credited."

    res.failure_stage = FailureStage.RETRIEVAL_MISS
    return res


def score_cases(
    cases: Sequence[GoldenCase],
    search_fn: Callable[[str, int], Sequence[Hit]],
    *,
    top_k: int = 10,
    pass_at: int = 5,
    in_index: Callable[[GoldEvidence], bool] | None = None,
    allowances: Sequence[str] = (),
    golden_hash: str | None = None,
    golden_version: str | None = None,
) -> RunResult:
    """전 문항을 채점한다. `search_fn(query, top_k) -> [Hit]` 만 요구한다.

    🔴 **골든셋 판을 받아 결과에 싣는다** (RUNBOOK §6). 안 주면 `None` 이고,
    그건 *"어느 run 과 비교 가능한지 모른다"* 는 뜻이다 — **0 이나 빈 문자열로 뭉개지 않는다.**
    `LoadResult` 가 계산한 값을 그대로 넘긴다.
    """
    out = RunResult(top_k=top_k, allowances=list(allowances),
                    golden_hash=golden_hash, golden_version=golden_version)
    for c in cases:
        hits = list(search_fn(c.query, top_k))
        out.cases.append(score_case(c, hits, top_k=top_k, pass_at=pass_at, in_index=in_index))
    return out
