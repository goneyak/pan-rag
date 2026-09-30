"""**실행 정체성 축이 조용히 선택되지 않는지** 고정한다 (audit C4-A).

🔴 **완료 조건은 숫자가 아니다.** `SILENT_DEFAULT 11 → 0` 이 목표가 아니라
***"무엇을 실행했는지를 바꿀 수 있는 값이 조용히 선택되는 경우 = 0"*** 이다.
그래서 알고리즘 선택값(`TABLE_CHUNKER`·`REPEAT_HEADER`)은 **일부러 남겨두고**,
아래 `ALGORITHM_AXES` 로 **분류를 명시**한다 — 안 적으면 다음 사람이 빠뜨린 것으로 읽는다.

▲ **한 곳만 고치면 C4 는 자리를 옮긴다.** `embed_run` 만 `required` 로 바꾸고
`wiring` 에 `bge-m3` 가 남아 있으면 아무것도 안 고친 것이다 — 아래 전수 검사가 그걸 본다.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ROOT / "runners"
sys.path.insert(0, str(RUNNERS))

import identity  # noqa: E402

#: 🔴 *"무엇을 실행했나"* 를 바꾼다 — 기본값이 있으면 안 된다
IDENTITY_AXES = ("RAGKIT_VERIFIER",)
# 🔴 P0-2 2e — `EMBED_MODEL`·`INDEX_RUN` 은 identity 가 아니라 **recipe 축**이 됐다

#: ▲ *"어떻게 계산하나"* — 기본값이 있어도 된다. **제자리는 Recipe 이고 측정 뒤에 옮긴다**
ALGORITHM_AXES = ("RAGKIT_TABLE_CHUNKER", "RAGKIT_REPEAT_HEADER",
                  "RAGKIT_EMBED_MODEL", "RAGKIT_INDEX_RUN")   # 전부 recipe 축 (P0-2)


# ── ① 안 주면 선다 ────────────────────────────────────────────────────
@pytest.mark.parametrize("env", IDENTITY_AXES)
def test_identity_axis_fails_fast_when_undeclared(env: str, monkeypatch):
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(SystemExit) as e:
        identity.require(env)
    assert env in str(e.value) and "기본값은 없다" in str(e.value)


@pytest.mark.parametrize("env", IDENTITY_AXES)
def test_blank_is_not_a_declaration(env: str, monkeypatch):
    """🔴 빈 문자열은 선언이 아니다 — *"줬는데 비었다"* 를 통과로 읽지 않는다."""
    monkeypatch.setenv(env, "   ")
    with pytest.raises(SystemExit):
        identity.require(env)


@pytest.mark.parametrize("env", IDENTITY_AXES)
def test_declared_value_comes_back(env: str, monkeypatch):
    monkeypatch.setenv(env, "선언된값")
    assert identity.require(env) == "선언된값"


def test_algorithm_axes_are_not_identity():
    """▲ **분류를 코드로 박는다.** 섞으면 알고리즘 실험이 매번 선다."""
    for env in ALGORITHM_AXES:
        assert env not in identity.AXES
        with pytest.raises(KeyError):
            identity.require(env)


# ── ② 해석이 **한 곳**이다 — 자리만 옮기지 않았나 ─────────────────────
def _env_defaults(path: Path) -> list[str]:
    """`os.environ.get(X, <기본값>)` 과 `c.get(...) or "<기본값>"` 둘 다 본다.

    🔴 두 번째 형태는 **1차 audit 이 못 잡았다** (`exp_run`). 패턴을 넓히지 않으면
    *"전수"* 가 거짓이 된다.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
           and n.func.attr == "get" and len(n.args) == 2:
            code = ast.unparse(n)
            if any(a in code for a in IDENTITY_AXES):
                out.append(f"{path.name}:{n.lineno} {code[:60]}")
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or):
            code = ast.unparse(n)
            # 🔴 **빈 문자열은 기본값이 아니다.** `or ""` 는 정규화(그다음 줄에서 터뜨린다)고,
            # `or "bge-m3"` 는 조용한 선택이다. 둘을 같이 잡으면 검사가 fail-fast 관용구를
            # 막아 **고친 사람이 검사를 끄게 된다**
            picks = [v.value for v in n.values
                     if isinstance(v, ast.Constant) and isinstance(v.value, str)
                     and v.value.strip()]
            if "embed_model" in code and picks:
                out.append(f"{path.name}:{n.lineno} {code[:60]}")
    return out


def test_no_runner_resolves_identity_on_its_own():
    """🔴 **전수다.** `identity.py` 말고 아무도 기본값을 갖지 않는다."""
    offenders = []
    for p in sorted(RUNNERS.glob("*.py")):
        if p.name == "identity.py":
            continue
        try:
            offenders += _env_defaults(p)
        except SyntaxError:
            continue
    assert not offenders, f"identity 축에 기본값이 남아 있다 — {offenders}"


def test_identity_module_itself_has_no_default():
    src = (RUNNERS / "identity.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
           and n.func.attr == "get":
            assert len(n.args) == 1, f"identity.py 가 기본값을 갖는다 — {ast.unparse(n)}"


#: `RAGKIT_*` 문자열을 가져도 되는 곳 — **사유를 적을 때만 예외다**
ENV_LITERAL_ALLOWED = {
    # RUNBOOK 단계 **인벤토리**다. 이미 `./run.sh …` 를 문자열로 갖고 있다 —
    # CLI 를 *실행*하는 게 아니라 *어떻게 재는지 적어두는* 자리라 성격이 다르다.
    # ▲ 여기 적힌 명령이 낡으면 `parts` 가 **따라 치면 서는 지시**를 띄운다
    "rag/stages.py": "RUNBOOK 인벤토리 — 실행이 아니라 지시문",
}


#: 환경을 읽어도 되는 곳 — **사유를 적을 때만 예외다**
ENV_READ_ALLOWED = {
    # 🔴 **audit C5 (자격증명이 사용자 홈·환경에 결합).** `DATABRICKS_HOST/TOKEN` 과
    # `~/.databrickscfg` 를 읽는다. **identity 축(C4-A)과 다른 문제**고,
    # *"pan-rag 은 kit · deployment 는 별도"* 결단에 따라 **deployment 프로젝트로 내렸다**.
    # 여기 적어두는 이유는 **내렸다는 사실을 남기기 위해서**다 — 빠뜨린 것이 아니다
    "rag/generators/databricks_chat.py": "C5 — deployment 프로젝트로 내렸다",
}


def test_rag_package_never_reads_env():
    """🔴 **읽는 것**을 막는다 — `rag/` 가 환경을 읽으면 고칠 자리가 두 곳이 된다."""
    offenders = []
    for p in sorted((ROOT / "rag").rglob("*.py")):
        if "tests" in p.parts or str(p.relative_to(ROOT)) in ENV_READ_ALLOWED:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == "environ":
                offenders.append(f"{p.relative_to(ROOT)}:{n.lineno}")
            if isinstance(n, ast.Name) and n.id == "getenv":
                offenders.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert not offenders, f"rag/ 가 환경변수를 읽는다 — {offenders}"


def test_rag_package_does_not_name_env_axes_outside_the_inventory():
    """▲ **이름을 아는 것**은 읽는 것과 다르다 — 다만 새는 곳을 늘리지 않는다."""
    offenders = []
    for p in sorted((ROOT / "rag").rglob("*.py")):
        if "tests" in p.parts:
            continue
        rel = str(p.relative_to(ROOT))
        tree = ast.parse(p.read_text(encoding="utf-8"))
        docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))}
        for c in ast.walk(tree):
            if isinstance(c, ast.Constant) and isinstance(c.value, str) \
               and c.value not in docs and "RAGKIT_" in c.value \
               and rel not in ENV_LITERAL_ALLOWED:
                offenders.append(f"{rel}:{c.lineno}")
    assert not offenders, (
        f"rag/ 가 RAGKIT_* 를 안다 — {offenders}. "
        "사유와 함께 ENV_LITERAL_ALLOWED 에 올리거나 CLI 층으로 내린다")


# ── ③ 무엇이 선언됐는지 기록할 수 있다 ────────────────────────────────
def test_declared_is_recordable(monkeypatch):
    """**구성이 결과 안에 있어야** 나중에 런 파일만 보고 안다 (D-042 와 같은 이유)."""
    for e in IDENTITY_AXES:
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv("RAGKIT_VERIFIER", "reviewer-x")
    assert identity.declared() == {"RAGKIT_VERIFIER": "reviewer-x"}
