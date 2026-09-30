"""부품판이 **없는 구멍을 보고하지 않는다** — `parts.py` 의 적재 실패 판독.

🔴 **왜 이 테스트가 있나** `[2026-09-28]` — `parts` 는 일부러 가벼운 환경에서 돌아서
`pypdf`·`bs4`·`databricks-sdk` 가 늘 없다. 그걸 그대로 *"적재 실패"* 로 찍은 탓에
**PDF·HTML 파서를 "없다" 고 두 번 오진했다.** 실제로는 `run.sh` 가 그 명령에 깔아준다.

▲ **실물 `load_builtins()` 에 기대지 않는다** — `./run.sh test` 환경에는 `pypdf` 가 있어서
실패가 재현되지 않는다. 그래서 **합성 입력으로 판독 함수만** 잰다. 환경에 따라 통과 여부가
달라지는 테스트는 회귀를 못 잡는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

RUNNERS = Path(__file__).resolve().parents[2] / "runners"
sys.path.insert(0, str(RUNNERS))
import parts                                                       # noqa: E402


# ── ① import 이름 → 배포 이름 ────────────────────────────────────────────
def test_missing_dist_maps_import_name_to_dist_name():
    """`--with` 는 배포 이름을 쓴다. import 이름과 다른 것을 못 맞추면 **미선언으로 오판한다**."""
    assert parts.missing_dist("No module named 'bs4'") == "beautifulsoup4"
    assert parts.missing_dist("No module named 'databricks'") == "databricks-sdk"
    # 같은 것은 그대로
    assert parts.missing_dist("No module named 'pypdf'") == "pypdf"
    # 하위 모듈이면 최상위만 본다
    assert parts.missing_dist("No module named 'databricks.sdk'") == "databricks-sdk"


def test_missing_dist_returns_none_for_non_dependency_failure():
    """🔴 의존성이 아닌 실패를 `None` 으로 돌린다 — 안 그러면 **진짜 결함이 "설치하면 된다" 로 덮인다**."""
    assert parts.missing_dist("invalid syntax (pdf.py, line 12)") is None
    assert parts.missing_dist("cannot import name 'X' from partially initialized module") is None


# ── ② 실패한 패키지가 그 아래 선언까지 막는다 ────────────────────────────
def test_blocking_keys_matches_package_above_declaration():
    """선언은 `rag.structure.pdf.outline`, 실패 키는 패키지 `rag.structure.pdf` 다.

    등호만 쓰면 안 걸려서 **"설치 안 됨" 분기가 한 번도 안 돌았다** (실측 2026-09-28).
    """
    failed = {"rag.structure.pdf"}
    assert parts.blocking_keys("rag.structure.pdf.outline", failed) == ["rag.structure.pdf"]
    assert parts.blocking_keys("rag.structure.pdf", failed) == ["rag.structure.pdf"]


def test_blocking_keys_ignores_failure_below_declaration():
    """▲ 반대 방향은 세지 않는다 — 선언 모듈이 올라왔으면 **등록은 됐을 수 있다**."""
    assert parts.blocking_keys("rag.profilers.pdf", {"rag.profilers.pdf.core"}) == []


def test_blocking_keys_does_not_match_sibling_prefix():
    """`rag.parsers.html` 이 `rag.parsers.htmlx` 를 막지 않는다 — 점 경계를 본다."""
    assert parts.blocking_keys("rag.parsers.htmlx", {"rag.parsers.html"}) == []


# ── ③ `run.sh` 가 정본이다 ───────────────────────────────────────────────
def test_declared_deps_reads_run_sh_as_source_of_truth():
    """목록을 코드에 복사하지 않고 **`pyproject.toml` 의 묶음 × `run.sh` 의 extras** 를 읽는다 (2026-09-29).
    두 곳에 목록을 두면 곧 갈라진다."""
    deps = parts.declared_deps()
    # `parse` 가 세 개를 선언한다 — 이게 깨지면 상태판이 다시 거짓 구멍을 보고한다
    for dist in ("pypdf", "databricks-sdk", "beautifulsoup4"):
        assert "parse" in deps.get(dist, []), f"{dist} 를 parse 가 선언하지 않는다"
    # 버전·따옴표가 붙은 것은 이름만 남는다
    assert "pydantic" in deps
    assert not any(">" in k or "'" in k for k in deps), "배포 이름에 버전·따옴표가 섞였다"


# ── ④ 두 사유를 가른다 ───────────────────────────────────────────────────
def test_split_failures_separates_env_only_from_unmet():
    """`run.sh` 가 선언한 것은 **이 환경에만 없다**. 아무도 안 까는 것만 진짜 구멍이다."""
    env_only, unmet = parts.split_failures({
        "rag.parsers.html": "No module named 'bs4'",              # run.sh parse 가 깐다
        "rag.parsers.nope": "No module named 'nonexistent_pkg'",  # 아무도 안 깐다
        "rag.parsers.broken": "invalid syntax",                   # 의존성 문제가 아니다
    })
    assert env_only == {"rag.parsers.html"}
    assert unmet == {"rag.parsers.nope", "rag.parsers.broken"}


def test_dep_split_does_not_intersect_by_name():
    """🔴 막힌 선언과 실패 키는 **이름이 다르다.** 교집합으로 세면 늘 0 이 되어 전부 미선언으로 오판한다."""
    failed = {"rag.structure.pdf"}
    env_only = {"rag.structure.pdf"}
    n_env, n_unmet = parts.dep_split("section_source", failed, env_only)
    # 선언 하나(`rag.structure.pdf.outline`)가 막혀 있고, 그건 **명령 환경** 쪽이다
    assert (n_env, n_unmet) == (1, 0), "패키지로 막힌 선언을 미선언으로 셌다"


def test_dep_split_reports_real_gap_as_unmet():
    """아무도 안 까는 의존성은 **진짜 구멍으로 센다** — 거짓 안심이 거짓 경고보다 나쁘다."""
    failed = {"rag.structure.pdf"}
    n_env, n_unmet = parts.dep_split("section_source", failed, env_only=set())
    assert (n_env, n_unmet) == (0, 1)
