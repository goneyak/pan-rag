"""골든셋 관문 — **지금 평가에 써도 되는가.**

세 책임 중 여기는 *허가*다. *무엇인가*는 `rag/schema/case.py`, *근거가 충분한가*는
코퍼스 policy 가 갖는다.

이 모듈이 존재하는 이유는 하나다 — **막는 것보다 무엇을 허용했는지 아는 것이 중요하다.**
framework ⑨: *"파일 두 개로만 가르면 경로를 바꿔 읽는 것으로 우회되고 **그 우회가 기록에 안 남는다**."*
그래서 `LoadResult` 는 통과한 문항만이 아니라 **무엇을 느슨하게 열었는지**(`allowances`)를
함께 돌려준다. 평가 결과를 보고할 때 이 줄이 같이 나가야 점수를 해석할 수 있다.

`[실측 2026-09-14]` 이 관문이 실제로 필요한 이유:
`approved` 는 **원본 대조**를 요구하는데(`GoldenCase` 불변식), 이 코퍼스의 1차 대조는
**파싱본**으로 했다. 파싱본은 우리 파이프라인 출력이라 파서가 놓친 것이 거기에도 없다 —
V28 이 파싱본에선 `1.92.02.1` 로 뭉개져 판단 불가였다가 원본 그림에서 `1.9 2.0 2.1` 로
확인된 것이 그 실증이다. 그 차이를 `status` 에서 뭉개는 대신 **여기서 명시적으로 연다.**
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from pydantic import Field

from rag.schema.case import CaseSplit, CaseStatus, GoldenCase
from rag.schema.document import StrictModel

# 성숙도 순서. `retired` 는 순서에 없다 — 어떤 문턱으로도 통과시키지 않는다
_ORDER: dict[CaseStatus, int] = {
    CaseStatus.DRAFT: 0,
    CaseStatus.REVIEWED: 1,
    CaseStatus.APPROVED: 2,
}


class LoadResult(StrictModel):
    """무엇이 들어왔고 **무엇을 열어줬나.**"""

    cases: list[GoldenCase] = Field(default_factory=list)
    total: int = 0

    # ── 골든셋 판 — RUNBOOK §6 게이트 ───────────────────────────────────
    #: 🔴 **내용 해시가 정체다.** RUNBOOK §6 이 막는 것은 수정이 아니라
    #: *"판을 안 올리고 고치는 것"* 이다. 라벨은 사람이 쓰므로 안 올릴 수 있지만
    #: 해시는 **고치는 순간 바뀐다** — 그래서 이쪽이 판정 근거다
    golden_hash: str | None = None
    golden_sha256: str | None = None  # full digest alongside the historical short hash
    #: 사람이 붙인 판 이름. `<골든셋>.version` 파일 한 줄에서 읽는다.
    #: **없으면 `None`** — *"판이 선언되지 않았다"* 이지 *"판이 없다"* 가 아니다
    golden_version: str | None = None
    excluded: dict[str, int] = Field(default_factory=dict)   # 사유 → 건수
    allowances: list[str] = Field(default_factory=list)      # **느슨하게 연 것.** 결과에 같이 나간다
    #: `frozen_regression` 으로 들어온 문항 수 — 반복 관측된 것. **held-out 근거가 아니다** (P-070)
    frozen_regression: int = 0

    @property
    def strict(self) -> bool:
        """아무것도 느슨하게 열지 않았나. `False` 면 점수에 단서가 붙는다."""
        return not self.allowances

    def summary(self) -> str:
        head = f"{len(self.cases)}/{self.total}건 통과"
        if self.excluded:
            head += " · 제외 " + " · ".join(f"{k} {v}" for k, v in sorted(self.excluded.items()))
        if self.allowances:
            head += "\n  ▲ 허용: " + " / ".join(self.allowances)
        if self.frozen_regression:
            head += (f"\n  ▲ frozen_regression {self.frozen_regression}건 — 개발 중 반복 관측된 문항. "
                     f"회귀 기준이지 **held-out 근거가 아니다** (P-070)")
        return head


def load_golden(
    path: str | Path,
    *,
    split: CaseSplit = CaseSplit.DEV,
    min_status: CaseStatus = CaseStatus.APPROVED,
    unlock_heldout: bool = False,
    unlock_reason: str | None = None,
    unlock_log: str | Path | None = None,
) -> LoadResult:
    """골든셋을 읽고 관문을 적용한다.

    Args:
        split: 기본은 `dev` — `dev` 와 `frozen_regression` 을 **같이** 읽는다(둘 다 튜닝에 노출된 문항).
            `frozen_regression` 을 주면 그것만. `heldout` 은 `unlock_heldout=True` 없이 열리지 않는다.
        min_status: 이 성숙도 이상만 통과. `approved` 미만을 주면 **허용 기록이 남는다**.
        unlock_heldout: 봉인 해제. `unlock_reason` 이 **필수**다 — 이유 없는 해제는 막는다.
        unlock_log: 해제를 append 할 JSONL 경로. 코퍼스 쪽 파일이라 **호출자가 준다**
            (범용 코드가 `corpus/...` 을 알면 안 된다).

    막는 것이 목적이 아니다. **해제는 되지만 반드시 남는다.**
    """
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    cases = [GoldenCase(**r) for r in rows]
    if len({c.case_id for c in cases}) != len(cases):
        raise ValueError("duplicate golden case ID")
    if min_status not in _ORDER:
        raise ValueError("minimum status must be active")

    # 🔴 **판을 여기서 붙인다** — 읽는 자리가 하나이므로 빠뜨릴 수 없다.
    # 러너마다 붙이게 하면 **어떤 런은 판이 없고 어떤 런은 있다**
    vfile = path.with_suffix(path.suffix + ".version")
    result = LoadResult(
        total=len(cases),
        golden_hash="sha256:" + hashlib.sha256(raw).hexdigest()[:16],
        golden_sha256="sha256:" + hashlib.sha256(raw).hexdigest(),
        golden_version=(vfile.read_text(encoding="utf-8").strip() or None)
        if vfile.is_file() else None)
    excluded: dict[str, int] = {}

    if split is CaseSplit.HELDOUT and not unlock_heldout:
        # 봉인을 조용히 통과시키지 않는다. 빈 결과가 아니라 **에러**다 —
        # 빈 결과를 돌려주면 "문항이 없네" 로 읽고 원인을 못 찾는다
        raise PermissionError(
            "heldout 은 봉인이다. 열려면 unlock_heldout=True 와 unlock_reason 을 준다. "
            "framework ⑨ — 봉인을 지키는 것보다 **몇 번 깼는지 아는 것**이 중요하다"
        )

    if unlock_heldout:
        if not (unlock_reason or "").strip():
            raise ValueError("unlock_heldout=True 이면 unlock_reason 이 필수다")
        result.allowances.append(f"heldout 봉인 해제 — {unlock_reason}")
        if unlock_log is not None:
            p = Path(unlock_log)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(
                    {"at": datetime.now().isoformat(timespec="seconds"),
                     "split": split.value, "reason": unlock_reason, "source": str(path)},
                    ensure_ascii=False) + "\n")

    if min_status is not CaseStatus.APPROVED:
        n_low = sum(1 for c in cases if c.split in ({split} | ({CaseSplit.FROZEN_REGRESSION} if split is CaseSplit.DEV else set()))
                    and _ORDER.get(c.status, -1) >= _ORDER[min_status]
                    and c.status is not CaseStatus.APPROVED)
        result.allowances.append(
            f"min_status={min_status.value} — approved 미만 {n_low}건이 들어왔다. "
            "이 문항들은 원본 대조가 아닐 수 있다")

    # dev 로 읽으면 frozen_regression 도 들어온다 — 둘 다 개발 중 노출된 문항이라 "봉인" 이 아니다.
    # heldout 만 가른다. 무엇이 frozen 인지는 결과에 **표시**한다 (P-070)
    wanted = {split} | ({CaseSplit.FROZEN_REGRESSION} if split is CaseSplit.DEV else set())
    keep: list[GoldenCase] = []
    for c in cases:
        if c.split not in wanted:
            excluded["다른 split"] = excluded.get("다른 split", 0) + 1
            continue
        if c.status is CaseStatus.RETIRED:
            excluded["retired"] = excluded.get("retired", 0) + 1
            continue
        if _ORDER.get(c.status, -1) < _ORDER[min_status]:
            excluded[f"status<{min_status.value}"] = excluded.get(f"status<{min_status.value}", 0) + 1
            continue
        keep.append(c)

    # 성숙도와 **대조 기록**은 다른 축이다. `reviewed` 인데 기록이 아예 없는 문항이
    # 섞이면 "무엇을 근거로 통과시켰나" 를 나중에 못 가린다
    n_unverified = sum(1 for c in keep if c.verification is None)
    if n_unverified:
        result.allowances.append(
            f"대조 기록이 없는 문항 {n_unverified}건이 들어왔다 "
            f"({', '.join(c.case_id for c in keep if c.verification is None)})")

    result.cases = keep
    result.excluded = excluded
    result.frozen_regression = sum(1 for c in keep if c.split is CaseSplit.FROZEN_REGRESSION)
    return result
