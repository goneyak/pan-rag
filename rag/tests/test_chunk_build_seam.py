"""청킹 조립이 **라이브러리 자리**에 있는지 고정한다 (audit C1).

🔴 **왜 생겼나 — `[09-21 audit]`.** 조립이 `runners/chunk_probe.py` **모듈 본문**에 있어서
import 가 곧 실행이었다. 그래서 이 계산이 필요한 러너들이 전부 이렇게 우회했다.

    sys.argv = ["chunk_probe.py", DOC]
    with redirect_stdout(io.StringIO()):
        ns = runpy.run_path(..., run_name="__probe__")
    chunks = ns["chunks"]

`runpy` 7건은 **증상 하나가 아니라 원인 하나의 증상 일곱**이었다.

▲ **이 테스트가 막는 것은 재발이다.** 다음 사람이 조립을 러너 본문으로 되돌리거나
새 러너가 `runpy` 로 우회하기 시작하면 여기서 걸린다. 모집단은 `runners/*.py` 전수다.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ROOT / "runners"
PROBE = RUNNERS / "chunk_probe.py"

#: I/O·실행으로 보는 호출. `chunk_probe` 모듈 **최상위**에 이게 있으면 안 된다
IO_CALLS = {"open", "read_text", "write_text", "load", "loads", "glob", "print",
            "run_path", "run", "mkdir", "load_elements", "load_structure",
            "build_chunks", "default_document"}


def _tree(p: Path) -> ast.Module:
    return ast.parse(p.read_text(encoding="utf-8"))


def _top_level(tree: ast.Module):
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                          ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            continue
        if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test):
            continue
        yield n


# ── ① import 해도 아무 일도 일어나지 않는다 ──────────────────────────────
def test_chunk_probe_does_nothing_on_import():
    """🔴 **이게 계약이다.** 여기가 깨지면 `runpy` 우회가 다시 생긴다."""
    bad = []
    for n in _top_level(_tree(PROBE)):
        code = ast.unparse(n).replace("\n", " ")
        for call in (c.func for c in ast.walk(n) if isinstance(c, ast.Call)):
            name = getattr(call, "id", None) or getattr(call, "attr", None)
            if name in IO_CALLS:
                bad.append(f"{n.lineno}: {code[:60]}")
                break
    assert not bad, f"chunk_probe 최상위에 실행이 남아 있다 — {bad}"


def test_chunk_probe_keeps_only_cli_and_reporting():
    """조립 함수를 러너가 **다시 정의하지 않는다** — library 로 올린 것이 무의미해진다."""
    tree = _tree(PROBE)
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    # `read_axes`(env 해석)는 P0-2 2e 에서 지웠다 — 자리는 `probe_args`(명시 recipe)가 받는다
    assert defined <= {"recipe_chunk_args", "probe_args", "probe", "report", "main"}, \
        f"예상 밖 정의 — {defined}"
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "build_chunks" in called, "조립 정본을 안 쓴다"


# ── ② 아무도 `chunk_probe` 를 runpy 로 실행하지 않는다 ────────────────────
def test_no_runner_shells_into_chunk_probe():
    """🔴 **전수다.** 새 러너가 우회를 시작하면 여기서 걸린다."""
    offenders = []
    for p in sorted(RUNNERS.glob("*.py")):
        try:
            tree = _tree(p)
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) \
               and n.value.id == "runpy":
                offenders.append(f"{p.name}:{n.lineno}")
    assert not offenders, f"`runpy` 로 러너를 실행한다 — {offenders}"


def test_no_runner_reads_globals_out_of_a_probe():
    """`ns["chunks"]` 처럼 **남의 전역**에서 결과를 꺼내지 않는다."""
    offenders = []
    for p in sorted(RUNNERS.glob("*.py")):
        src = p.read_text(encoding="utf-8")
        if 'ns["chunks"]' in src or 'ns["struct"]' in src or 'ns["router"]' in src:
            offenders.append(p.name)
    assert not offenders, f"전역에서 결과를 꺼낸다 — {offenders}"


# ── ③ 라이브러리는 CLI·코퍼스·환경변수를 모른다 ───────────────────────────
def test_library_knows_nothing_about_cli_or_corpus():
    """🔴 **여기가 새면 다음 C4 작업에서 고칠 자리가 두 곳이 된다.**"""
    src = (ROOT / "rag" / "chunkers" / "build.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not ({"argparse", "runpy", "subprocess", "_corpus", "runners"} & mods)
    # 🔴 **docstring 은 뺀다** — *"환경변수를 읽지 않는다"* 고 쓴 문장이 걸렸다.
    # 검사가 주석을 세기 시작하면 오탐이 계속 나고, 그러면 아무도 안 본다
    docs = {ast.get_docstring(n, clean=False) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))}
    code_strings = [c.value for c in ast.walk(tree)
                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    and c.value not in docs]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "environ" not in names and "getenv" not in names, "라이브러리가 환경변수를 읽는다"
    for lit in code_strings:
        assert "RAGKIT" not in lit and "corpus/" not in lit, \
            f"라이브러리가 CLI·코퍼스를 안다 — {lit[:40]!r}"


def test_build_chunks_requires_both_axes():
    """기본값을 두지 않는다 — 조용한 기본값이 C4 의 형태다."""
    import inspect

    from rag.chunkers import build_chunks
    sig = inspect.signature(build_chunks)
    for name in ("table_chunker", "repeat_header"):
        assert sig.parameters[name].default is inspect.Parameter.empty, \
            f"{name} 에 기본값이 있다"


def test_build_chunks_rejects_unknown_axis():
    from rag.chunkers import build_chunks
    with pytest.raises(ValueError, match="table_chunker"):
        build_chunks([], None, table_chunker="없는값", repeat_header=True,
                     structure_threshold=0.8, prose_target_tokens=512, prose_min_tokens=32,
                     block_max_chars=3000, record_min_cells=2)


def test_build_chunks_has_no_default_chunker_values():
    """🔴 P0-2 2e — 청커 값이 코드 기본값으로 조용히 채워지면 recipe 밖 설정이 된다."""
    import inspect
    from rag.chunkers import build_chunks
    ps = inspect.signature(build_chunks).parameters
    for name in ("table_chunker", "repeat_header", "structure_threshold", "prose_target_tokens",
                 "prose_min_tokens", "block_max_chars", "record_min_cells"):
        assert ps[name].default is inspect.Parameter.empty, f"{name} 에 기본값이 있다"


# ── ④ 결과 객체가 **실제 쓰이는 것만** 담는다 ─────────────────────────────
def test_result_carries_what_callers_actually_took():
    """🔴 `list[Chunk]` 만 돌려줬다면 `strategy_probe` 하나가 **우회로 남았다**.

    전수 확인 결과 꺼내가던 전역이 넷이었다 — `chunks`(6곳) · `struct`·`by_id`·`router`(1곳).
    """
    from rag.chunkers import ChunkBuildResult
    fields = set(ChunkBuildResult.__dataclass_fields__)
    assert {"chunks", "structure", "by_id", "router"} <= fields
