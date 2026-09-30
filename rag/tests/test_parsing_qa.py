"""Parsing QA — **구조 게이트만으로는 안 잡힌다**를 고정한다.

🔴 **이 파일이 지키는 사실** `[09-21 실측]` — 74건을 정정한 전/후로
`pages 5=5 · blocks 90=90 · empty 19=19 · tables 0=0`. 구조 지표는 거의 안 움직였다.
**구조 게이트는 원본 레인도 통과시킨다.** 가르는 것은 충실도 게이트뿐이다.

▲ **실제 코퍼스는 gitignore 다.** 그래서 아래를 둘로 나눴다 —
합성 픽스처로 **항상 도는 검사**와, 코퍼스가 있을 때만 도는 **회귀 인수조건**.
코퍼스가 없을 때 `skip` 하는 것은 *"통과"* 가 아니다 (사유를 적는다).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from rag.evaluation.parser_fidelity import (ParserFidelityReport,
                                            evaluate_parser_fidelity, load_units,
                                            norm)
from rag.evaluation.parsing_qa import (FidelityCriterion, QAVerdict,
                                       StructuralCriterion, check_fidelity,
                                       check_parsing_qa, check_structural)

ROOT = Path(__file__).resolve().parents[2]
ST = StructuralCriterion(min_pages=1, min_elements=2,
                         max_empty_ratio=0.30, max_duplicate_ratio=0.20)

#: 근거는 **표의 한 행**에 있다 — 라벨과 값이 같은 조각 안에 있어야 해결된다
ITEMS = [{"id": "F1", "q": "구독 비중은?", "type": "table-lookup",
          "evidence": [{"doc": "d", "page": 1, "label": "구독", "values": ["33.0"]}]}]


#: 맞은 라벨 / **틀린 라벨**. 숫자는 같다 — 그래서 구조 검사가 전부 통과한다
GOOD_LABEL, BAD_LABEL = "구독", "매출"


def _units(label: str, value: str = "33.0") -> list[dict]:
    """한 문서 · 한 페이지 · 표 하나. **라벨만 갈아끼운다**(= 의미 오류 재현).

    ▲ `_n` 은 반드시 코어의 `norm()` 으로 만든다 — 손으로 만들면 규약이 갈린다.
    """
    html = (f"<table><tr><th>항목</th><th>비중</th></tr>"
            f"<tr><td>{label}</td><td>{value}</td></tr></table>")
    rows = [{"doc_id": "d", "page": 1, "type": "table", "text": html},
            {"doc_id": "d", "page": 1, "type": "heading", "text": "요약"}]
    for r in rows:
        r["_n"] = norm(r["text"])
    return rows


def _report(units):
    return evaluate_parser_fidelity(ITEMS, units, max_ambiguity=3)


# ── ① 구조만으로는 못 가른다 — 이 파일의 존재 이유 ────────────────────────
def test_structural_gate_passes_both_lanes():
    """🔴 **틀린 파싱과 맞은 파싱을 구조는 똑같이 통과시킨다.**"""
    good, bad = _units(GOOD_LABEL), _units(BAD_LABEL)   # 라벨만 틀렸다
    assert check_structural(good, ST).verdict is QAVerdict.PASS
    assert check_structural(bad, ST).verdict is QAVerdict.PASS
    # 구조 지표가 실제로 같은지까지 본다 — 다르면 위 주장이 약해진다
    assert check_structural(good, ST).stats["elements"] == \
        check_structural(bad, ST).stats["elements"]


def test_fidelity_gate_separates_them():
    """**충실도 게이트는 가른다.** 그게 두 층으로 나눈 이유다."""
    crit = FidelityCriterion(min_resolved=1, total_expected=1, cases_verified=True)
    assert check_fidelity(_report(_units(GOOD_LABEL)), crit).verdict is QAVerdict.PASS
    assert check_fidelity(_report(_units(BAD_LABEL)), crit).verdict is QAVerdict.FAIL


def test_structural_gate_says_what_it_cannot_see():
    """▲ **못 보는 것을 적는다.** 안 적으면 통과가 *'문제 없다'* 로 읽힌다."""
    r = check_structural(_units(GOOD_LABEL), ST)
    assert any("라벨" in s for s in r.not_checked)


# ── ② 검증 안 된 문항으로 판정하지 않는다 ─────────────────────────────────
def test_unverified_cases_are_not_measured_not_passed():
    """🔴 *'파서가 좋다'* 와 *'아직 못 잰다'* 를 같은 PASS 로 내면 게이트가 거짓말을 한다."""
    rep = _report(_units(GOOD_LABEL))            # 해결되는 파싱본
    crit = FidelityCriterion(min_resolved=1, total_expected=1, cases_verified=False)
    r = check_fidelity(rep, crit)
    assert r.verdict is QAVerdict.NOT_MEASURED
    assert r.blocked, "NOT_MEASURED 는 통과가 아니다"


def test_combined_verdict_is_not_pass_when_any_layer_is_not():
    rep = _report(_units(GOOD_LABEL))
    v, _ = check_parsing_qa(_units(GOOD_LABEL), rep, structural=ST,
                            fidelity=FidelityCriterion(1, total_expected=1, cases_verified=False))
    assert v is QAVerdict.NOT_MEASURED


# ── ③ 합격선이 계측기에 없다 ──────────────────────────────────────────────
def test_core_holds_no_threshold():
    """🔴 `5/6` 을 계측기에 박으면 한 코퍼스의 인수조건이 **범용 규칙**이 된다."""
    src = (ROOT / "rag" / "evaluation" / "parser_fidelity.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "min_resolved" not in names and "threshold" not in names
    fields = {f.name for f in ParserFidelityReport.__dataclass_fields__.values()}
    assert "verdict" not in fields and "passed" not in fields


def test_criteria_have_no_defaults():
    """코퍼스가 선언하지 않으면 **판정 자체가 안 된다** — 조용한 기본값을 두지 않는다."""
    import inspect
    for cls in (StructuralCriterion, FidelityCriterion):
        for f in cls.__dataclass_fields__.values():
            assert f.default is inspect.Parameter.empty or f.default.__class__.__name__ == "_MISSING_TYPE", \
                f"{cls.__name__}.{f.name} 에 기본값이 있다"


# ── ④ 게이트가 러너를 실행하거나 stdout 을 파싱하지 않는다 (audit C1 재발 방지) ──
@pytest.mark.parametrize("mod", ("parser_fidelity.py", "parsing_qa.py"))
def test_gate_does_not_shell_out_to_runners(mod: str):
    """🔴 **runner 출력을 읽는 구조로 만들면 C1 을 Parsing QA 에서 다시 만드는 것이다.**"""
    src = (ROOT / "rag" / "evaluation" / mod).read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not ({"runpy", "subprocess", "runners"} & mods), f"{mod} 가 러너를 실행한다"


def test_golden_build_uses_the_same_core():
    """`golden_build` 와 게이트가 **같은 계측기**를 부른다 — 판정 로직이 두 벌이면 갈라진다."""
    tree = ast.parse((ROOT / "runners" / "golden_build.py").read_text(encoding="utf-8"))
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "evaluate_parser_fidelity" in called
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert not ({"resolve", "row_unique", "has_value"} & defined), \
        "판정 함수를 러너가 다시 정의한다 — library 로 올린 것이 무의미해진다"


# ── ⑤ 회귀 인수조건 — 실제 두 레인 ────────────────────────────────────────
LANES = ROOT / "corpus" / "elements"
FIDELITY_ITEMS = ROOT / "corpus" / "golden" / "items.parser.jsonl"


@pytest.mark.skipif(not (LANES.exists() and FIDELITY_ITEMS.exists()),
                    reason="corpus/ 는 gitignore 다 — 배포본에는 없다. **통과가 아니라 못 잰 것**")
@pytest.mark.parametrize("lane,expect", [("m2026-07", QAVerdict.FAIL),
                                         ("m2026-07-r2", QAVerdict.PASS)])
def test_regression_r2_fails_r3_passes(lane: str, expect: QAVerdict):
    """🔴 **게이트 설계의 인수조건.** 이 둘을 구별 못 하면 게이트가 아니다."""
    items = [json.loads(l) for l in FIDELITY_ITEMS.read_text().splitlines() if l.strip()]
    units = load_units(LANES / f"{lane}.jsonl")
    rep = evaluate_parser_fidelity(items, units, max_ambiguity=3)
    verdict, _ = check_parsing_qa(
        units, rep,
        structural=StructuralCriterion(min_pages=5, min_elements=80,
                                       max_empty_ratio=0.30, max_duplicate_ratio=0.20),
        fidelity=FidelityCriterion(min_resolved=5, total_expected=6,
                                          cases_verified=True))
    assert verdict is expect, f"{lane} 이 {verdict.value} 다 (기대 {expect.value})"


# ── ⑥ 이 계측기가 **못 잡는 것** — 발견했으면 적는다 ─────────────────────
def test_superstring_label_is_a_known_blind_spot():
    """🔴 **라벨이 *늘어난* 오류는 안 잡힌다** `[09-21 발견]`.

    `resolve()` 가 **부분 문자열**로 맞춰서 라벨 `구독` 이 파싱본의 `구독료` 에 걸린다.
    행이 하나뿐이면 행 유일성 검사도 못 잡는다.
    ⇒ **충실도셋이 만능이 아니다.** 이 사각은 값을 더 묶거나 행 유일성이 잴 수 있는
    표에서만 좁혀진다. 통과를 *'의미가 맞다'* 로 읽지 않는다.
    ▲ 고치면 이 테스트가 터진다 — 그때 **고쳐졌다는 뜻**이니 기대를 뒤집는다.
    """
    crit = FidelityCriterion(min_resolved=1, total_expected=1, cases_verified=True)
    r = check_fidelity(_report(_units("구독료")), crit)
    assert r.verdict is QAVerdict.PASS, "사각이 메워졌다면 이 테스트를 뒤집는다"


# ── ⑦ 정책은 코퍼스가 선언한다 — 코드에 합격선이 없다 ─────────────────────
def test_policy_must_exist_and_be_complete(tmp_path: Path):
    """🔴 **빠진 값을 추측하지 않는다.** 조용한 기본값이 C4 의 형태다."""
    from rag.evaluation.parsing_qa import QAPolicyError, load_qa_policy
    with pytest.raises(QAPolicyError):
        load_qa_policy(tmp_path / "없다.json")
    half = tmp_path / "half.json"
    half.write_text(json.dumps({"structural": {"min_pages": 1, "min_elements": 1,
                                               "max_empty_ratio": 0.3,
                                               "max_duplicate_ratio": 0.2},
                                "fidelity": {"min_resolved": 1}}), encoding="utf-8")
    with pytest.raises(QAPolicyError):
        load_qa_policy(half)      # total_expected · min_case_status 가 없다


def test_policy_is_not_in_corpus_profile():
    """🔴 **프로필은 사실, 정책은 기준.** 섞으면 측정값과 통과 기준의 출처가 꼬인다."""
    prof = ROOT / "corpus" / "corpus-profile.json"
    if not prof.is_file():
        pytest.skip("corpus/ 는 gitignore 다 — 못 잰 것이지 통과가 아니다")
    raw = json.loads(prof.read_text(encoding="utf-8"))
    flat = json.dumps(raw, ensure_ascii=False)
    for word in ("min_resolved", "max_empty_ratio", "min_pages", "threshold"):
        assert word not in flat, f"프로필이 합격선을 갖고 있다 — {word}"


def test_fidelity_set_size_is_pinned():
    """🔴 **분모가 바뀐 것을 통과로 읽지 않는다.** 집합이 줄면 비율은 좋아진다."""
    rep = _report(_units(GOOD_LABEL))                     # total == 1
    crit = FidelityCriterion(min_resolved=1, total_expected=2, cases_verified=True)
    r = check_fidelity(rep, crit)
    assert r.verdict is QAVerdict.FAIL
    assert any("크기" in f for f in r.findings)


# ── ⑧ CLI 가 계약이다 — exit code 까지 ────────────────────────────────────
CLI_INPUTS = (ROOT / "corpus" / "golden" / "items.parser.jsonl",
              ROOT / "corpus" / "golden" / "queries.parser.jsonl",
              ROOT / "corpus" / "parsing-qa.json")


@pytest.mark.skipif(not all(p.exists() for p in CLI_INPUTS),
                    reason="corpus/ 는 gitignore 다 — **통과가 아니라 못 잰 것**")
@pytest.mark.parametrize("lane,code", [("m2026-07", 2), ("m2026-07-r2", 0)])
def test_cli_exit_code_is_the_gate(lane: str, code: int):
    """🔴 **CI 에 한 줄로 들어가려면 exit code 가 맞아야 한다.** 0 PASS · 2 FAIL."""
    import subprocess
    r = subprocess.run(
        ["./run.sh", "parsing-qa",
         "--parsed", f"corpus/elements/{lane}.jsonl",
         "--fidelity-items", "corpus/golden/items.parser.jsonl",
         "--fidelity-status", "corpus/golden/queries.parser.jsonl",
         "--policy", "corpus/parsing-qa.json", "--json"],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == code, f"{lane} exit={r.returncode} (기대 {code})\n{r.stderr[-400:]}"
    out = json.loads(r.stdout)
    assert out["verdict"] == ("PASS" if code == 0 else "FAIL")


@pytest.mark.skipif(not all(p.exists() for p in CLI_INPUTS),
                    reason="corpus/ 는 gitignore 다")
def test_cli_without_status_file_is_not_measured():
    """🔴 성숙도를 확인 못 하면 **3 번으로 떨어진다** — 0 으로 내보내지 않는다."""
    import subprocess
    r = subprocess.run(
        ["./run.sh", "parsing-qa", "--parsed", "corpus/elements/m2026-07-r2.jsonl",
         "--fidelity-items", "corpus/golden/items.parser.jsonl",
         "--policy", "corpus/parsing-qa.json", "--json"],
        cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 3
    assert json.loads(r.stdout)["verdict"] == "NOT_MEASURED"
