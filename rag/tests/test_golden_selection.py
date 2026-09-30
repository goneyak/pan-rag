"""평가 **모집단 선택**이 한 곳에 있는지 고정한다 (audit C2).

🔴 **왜 생겼나 — `[09-21 audit]`.** `load_golden` 호출처 일곱 중 여섯이 골든셋 경로와
`min_status` 를 각자 정했고, 셋은 **앞 코퍼스 파일명이 박혀** 있었다. 그래서 새 코퍼스에서
**대상 0건**이 됐는데, 그게 *"통과 0건"* 과 구분되지 않아 조용히 지나갔다.

**막으려는 것은 값이 아니라 drift 다** — 러너마다 *"reviewed 이상"*, *"approved 만"*,
*"split 을 먼저"* 로 갈리는 것. 값의 소유권을 사용자에게 넘기는 것만으로는 안 막힌다.
**그 값이 무엇을 뜻하는지**가 한 곳이어야 한다.

▲ 이 파일은 **정적 검사**(소스를 읽어 판정)를 포함한다 — 다음 사람이 복붙으로
같은 병을 되살리는 것을 막는 자리다. 모집단은 `runners/*.py` **전수**다.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ROOT / "runners"
sys.path.insert(0, str(RUNNERS))

from rag.evaluation import GoldenSelectionSpec, load_selected_golden   # noqa: E402
from rag.schema.case import CaseSplit, CaseStatus                      # noqa: E402

#: 이 계약을 지나야 하는 러너. **audit 이 센 모집단이다**
SELECTION_RUNNERS = ("answer_run.py", "answer_score.py", "judge_run.py",
                     "fail_diag.py", "guard_run.py", "pipe_check.py")

#: 계약 밖에 있는 것 — **이유를 적을 때만 예외다.** 빈칸으로 늘리지 않는다
ALLOWLIST = {
    # `eval_run` 은 `split`·`unlock_heldout`(봉인 해제 사유 기록) 축을 더 쓴다.
    # 공통 축이 아닌 것을 계약에 올리면 추정 설계가 되므로 **남겨두고 드러낸다**.
    # ▲ 하드코딩은 아니다 — 이미 인자로 받는다. C2 결함이 아니라 **미통합**이다
    "eval_run.py": "split·unlock_heldout 축을 더 쓴다 — 공통 축이 되면 편입한다",
}


def _src(name: str) -> ast.Module:
    return ast.parse((RUNNERS / name).read_text(encoding="utf-8"))


# ── ① 선택이 모집단을 실제로 가른다 ──────────────────────────────────────
def test_min_status_changes_the_population(tmp_path: Path) -> None:
    """🔴 **다른 선택이 다른 모집단을 내야 한다.** 같으면 이 축은 아무것도 안 하는 것이다."""
    f = tmp_path / "g.jsonl"
    rows = [
        '{"case_id":"A","query":"q","type":"table-lookup","answerable":true,'
        '"status":"draft","split":"dev"}',
        '{"case_id":"B","query":"q","type":"table-lookup","answerable":true,'
        '"status":"reviewed","split":"dev"}',
    ]
    f.write_text("\n".join(rows), encoding="utf-8")
    draft = load_selected_golden(GoldenSelectionSpec(f, CaseStatus.DRAFT))
    rev = load_selected_golden(GoldenSelectionSpec(f, CaseStatus.REVIEWED))
    assert {c.case_id for c in draft.cases} == {"A", "B"}
    assert {c.case_id for c in rev.cases} == {"B"}


def test_spec_rejects_raw_string_status() -> None:
    """문자열을 받아주면 **러너마다 파싱이 갈린다** — 그게 C2 의 형태다."""
    with pytest.raises(TypeError):
        GoldenSelectionSpec(path=Path("x"), min_status="draft")   # type: ignore[arg-type]


def test_split_is_explicit_not_implicit() -> None:
    """▲ **암묵 기본값을 한 곳으로 모았다.** 여섯 러너가 이름도 안 부르고 dev 만 보고 있었다."""
    import inspect
    from rag.evaluation import selection
    assert "CaseSplit.DEV" in inspect.getsource(selection.load_selected_golden)


# ── ② 여섯 러너가 같은 문을 지난다 ──────────────────────────────────────
@pytest.mark.parametrize("name", SELECTION_RUNNERS)
def test_runner_uses_the_contract(name: str) -> None:
    """`load_golden` 을 직접 부르지 않고 계약을 쓴다."""
    called = {n.func.id for n in ast.walk(_src(name))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "load_selected_golden" in called, f"{name} 이 계약을 안 쓴다"
    assert "load_golden" not in called, f"{name} 이 loader 를 직접 부른다"


@pytest.mark.parametrize("name", SELECTION_RUNNERS)
def test_runner_does_not_decide_the_population(name: str) -> None:
    """🔴 **러너가 status/split 을 리터럴로 정하지 않는다.** 이게 C2 의 본체다."""
    bad = [f"{n.value.id}.{n.attr}" for n in ast.walk(_src(name))
           if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
           and n.value.id in ("CaseStatus", "CaseSplit")]
    assert not bad, f"{name} 이 모집단을 직접 정한다 — {bad}"


@pytest.mark.parametrize("name", SELECTION_RUNNERS)
def test_runner_does_not_name_a_golden_file(name: str) -> None:
    """**골든셋 파일명을 코드가 알면 안 된다** — 코퍼스가 바뀌면 조용히 0건이 된다."""
    lit = [s.value for s in ast.walk(_src(name))
           if isinstance(s, ast.Constant) and isinstance(s.value, str)
           and s.value.endswith(".jsonl") and ("golden" in s.value or "cases" in s.value)]
    assert not lit, f"{name} 이 골든셋 파일명을 들고 있다 — {lit}"


# ── ③④ 안 주면 조용히 고르지 않고 **실패한다** ─────────────────────────
@pytest.mark.parametrize("name", SELECTION_RUNNERS)
@pytest.mark.parametrize("arg", ("--golden", "--min-status"))
def test_selection_args_have_no_default(name: str, arg: str) -> None:
    """🔴 기본값이 있으면 *"안 줬다"* 와 *"이걸 주기로 했다"* 가 구분되지 않는다."""
    src = (RUNNERS / name).read_text(encoding="utf-8")
    assert f'"{arg}"' not in src, (
        f"{name} 이 {arg} 를 직접 선언한다 — `add_golden_selection_args` 를 쓴다")
    assert "add_golden_selection_args" in src


def test_helper_marks_both_required() -> None:
    """helper 자신이 `required` 인가 — 여기서 새면 여섯 곳이 같이 샌다."""
    import argparse
    from golden_selection import add_golden_selection_args
    ap = argparse.ArgumentParser()
    add_golden_selection_args(ap)
    req = {a.dest for a in ap._actions if getattr(a, "required", False)}
    assert {"golden", "min_status"} <= req
    with pytest.raises(SystemExit):
        ap.parse_args([])                      # 안 주면 **선다**


# ── ⑤ 모집단이 좁아지지 않게 — 전수를 다시 센다 ─────────────────────────
def test_every_load_golden_caller_is_accounted_for() -> None:
    """🔴 *"전수 확인했다" 는 모집단과 제외분을 같이 적을 때만 성립한다.*

    새 러너가 `load_golden` 을 직접 부르기 시작하면 **여기서 걸린다** —
    그 러너는 계약에 편입되거나 사유와 함께 `ALLOWLIST` 에 올라야 한다.
    """
    callers = set()
    for p in sorted(RUNNERS.glob("*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:                    # 있으면 그 자체가 별건이다
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
               and n.func.id == "load_golden":
                callers.add(p.name)
    unaccounted = callers - set(ALLOWLIST)
    assert not unaccounted, (
        f"계약 밖에서 load_golden 을 부른다 — {sorted(unaccounted)}. "
        "계약에 편입하거나 사유와 함께 ALLOWLIST 에 올린다")
