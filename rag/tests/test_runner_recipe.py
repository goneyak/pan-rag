"""러너가 구성을 **recipe 에서만** 받는다 (P0-2 2b·2c 인수조건 1·3).

러너는 아무도 import 하지 않아 계약 테스트가 안 걸린다(CLAUDE.md 고칠 때 2). 그래서 **소스를
AST 로 읽어** 구조를 대조한다 — `test_index_contract` 와 같은 방식.
"""
from __future__ import annotations

import ast

import pytest

from rag.paths import PROJECT_ROOT
from rag.pipeline.spec import PipelineSpec

RUNNERS = PROJECT_ROOT / "runners"

#: recipe 로 옮긴 러너 → recipe 가 아닌 **호출** 인자(여기만 기본값을 가질 수 있다)
MIGRATED = {
    "eval_run.py": {"--recipe", "--golden", "--pass-at", "--min-status", "--split",
                    "--unlock-reason", "--out"},
    "answer_run.py": {"--recipe", "--cases", "--out"},
    "pipe_check.py": {"--recipe"},
    # 2e
    "embed_run.py": {"doc", "--recipe", "--plan-only", "--no-cache", "--ignore-snapshot"},
    "query.py": {"query", "--recipe"},
}
#: 진단 러너 — 구성을 **진단할 런의 기록**에서 받는다(`resolve_from_run`). 자기 구성을 안 만든다
DIAGNOSTIC = ("fail_diag.py", "guard_run.py")


def _tree(name: str) -> ast.AST:
    return ast.parse((RUNNERS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("runner", sorted(MIGRATED))
def test_algorithmic_cli_args_have_no_default(runner: str):
    """🔴 인수조건 1 — 알고리즘 인자는 `default=None`. 기본값이 있으면 recipe 를 조용히 덮는다."""
    bad = []
    for call in ast.walk(_tree(runner)):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "add_argument"):
            continue
        name = call.args[0].value
        if name in MIGRATED[runner]:
            continue
        default = next((k.value for k in call.keywords if k.arg == "default"), None)
        if not (default is None or (isinstance(default, ast.Constant) and default.value is None)):
            bad.append(name)
    assert not bad, f"{runner}: 알고리즘 인자에 기본값이 있다 — recipe 를 덮는다: {bad}"


@pytest.mark.parametrize("runner", sorted(MIGRATED))
def test_runner_resolves_recipe_and_not_spec_from_args(runner: str):
    """`spec_from_args` 는 env 와 자기 기본값을 섞는다. `PipelineSpec(...)` 리터럴도 같은 병이다
    (pipe_check 가 hybrid+soft+리랭커를 리터럴로 갖고 있었다)."""
    called = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
              for n in ast.walk(_tree(runner)) if isinstance(n, ast.Call)
              and isinstance(n.func, (ast.Name, ast.Attribute))}
    assert "resolve_recipe" in called
    assert "spec_from_args" not in called
    assert "PipelineSpec" not in called


@pytest.mark.parametrize("runner", sorted(MIGRATED))
def test_no_module_level_index_or_embedder(runner: str):
    """🔴 import 시점에 색인을 읽거나 identity 축을 풀면 recipe 로 불러도 env 를 요구한다
    (pipe_check 는 모듈 전역에서 `load_index(EDITIONS)` 를 불렀다)."""
    tree = _tree(runner)
    top = [n for stmt in tree.body if isinstance(stmt, (ast.Assign, ast.Expr))
           for n in ast.walk(stmt) if isinstance(n, ast.Call)]
    names = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in top
             if isinstance(n.func, (ast.Name, ast.Attribute))}
    assert not names & {"load_index", "build_embedder", "index_run", "embed_model"}, names


def test_legacy_env_list_is_single_and_complete():
    """거부 목록은 `wiring` 한 곳 — 러너마다 두면 한 러너만 env 를 받게 된다."""
    src = (RUNNERS / "wiring.py").read_text(encoding="utf-8")
    start = src.index("LEGACY_ALGO_ENV = (")
    ns: dict = {}
    exec(src[start:src.index(")", start) + 1], ns)
    assert set(ns["LEGACY_ALGO_ENV"]) == {"RAGKIT_INDEX_RUN", "RAGKIT_EMBED_MODEL",
                                          "RAGKIT_TABLE_CHUNKER", "RAGKIT_REPEAT_HEADER"}
    for runner in MIGRATED:
        assert "LEGACY_ALGO_ENV = (" not in (RUNNERS / runner).read_text(encoding="utf-8")
    assert {"embed_model", "table_chunker", "repeat_header"} <= set(PipelineSpec.model_fields)


def test_exp_run_rejects_legacy_env_at_entry():
    """exp_run 은 eval 을 env 를 떼고 부른다 — 입구에서 안 막으면 사용자 env 가 **조용히 무시된다**."""
    called = {n.func.id for n in ast.walk(_tree("exp_run.py"))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "reject_legacy_env" in called



@pytest.mark.parametrize("runner", DIAGNOSTIC)
def test_diagnostic_runner_takes_config_from_the_run(runner: str):
    """🔴 진단 러너가 **새로운 알고리즘 설정의 출처가 되면 안 된다** (2e)."""
    called = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr
              for n in ast.walk(_tree(runner)) if isinstance(n, ast.Call)
              and isinstance(n.func, (ast.Name, ast.Attribute))}
    assert "resolve_from_run" in called
    assert not called & {"spec_from_args", "PipelineSpec", "resolve_recipe"}, called
    # 알고리즘 argparse 인자가 없다 — 검색 축을 CLI 로 받으면 런과 다른 구성이 된다
    flags = {n.args[0].value for n in ast.walk(_tree(runner))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "add_argument"}
    assert not flags & {"--retriever", "--reranker", "--filter", "--candidate-k", "--top-k",
                        "--soft-penalty", "--filter-config"}, flags


def test_no_helper_is_called_without_its_config():
    """🔴 **두 번째 설정 통로 금지** (2e) — 인자 없이 부르면 env 를 읽던 도우미들.
    `probe(doc)` · `load_index(eds)` · `build_embedder()` 가 한 곳이라도 남으면 선다."""
    bad = []
    for p in sorted(RUNNERS.glob("*.py")):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
                continue
            kw = {k.arg for k in n.keywords}
            if n.func.id == "probe" and "chunk_args" not in kw:
                bad.append(f"{p.name}:{n.lineno} probe(...) chunk_args 없음")
            if n.func.id == "load_index" and len(n.args) < 2:
                bad.append(f"{p.name}:{n.lineno} load_index(...) resolved 없음")
            if n.func.id == "build_embedder" and not n.args:
                bad.append(f"{p.name}:{n.lineno} build_embedder() spec 없음")
    assert not bad, bad


def test_no_runner_reads_recipe_axes_from_identity():
    """`identity.embed_model()`·`index_run()` 은 지웠다 — 되살아나면 선다."""
    import sys
    if str(RUNNERS) not in sys.path:                        # 단독 실행에서도 서게 한다
        sys.path.insert(0, str(RUNNERS))
    import identity
    assert not hasattr(identity, "embed_model") and not hasattr(identity, "index_run")
    assert set(identity.AXES) == {"RAGKIT_VERIFIER"}
