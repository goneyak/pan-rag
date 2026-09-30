"""루트 해결 — **repo 를 어디에 풀어도 repo 안을 가리켜야 한다.**

🔴 **왜 이 파일이 생겼나 `[실측 2026-09-16]`** — runner 27개가 각자 `parents[2]` 로 루트를
세고 있었고, 그게 **프로젝트 폴더 밖**을 가리켰다. `lab/bin/` 에서 `runners/` 로 올라오며
깊이가 줄었는데 안 고친 것이다. **테스트 170건이 이걸 못 잡았다** — 그 27개를
아무도 import 하지 않기 때문이다. 그래서 여기서는 **소스를 직접 읽어서** 검사한다.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rag.paths import PROJECT_ROOT

REPO = Path(__file__).resolve().parents[2]


def test_project_root_is_the_repo():
    # 루트라면 이것들이 있어야 한다. 하나라도 없으면 엉뚱한 곳을 가리키는 것이다
    for must in ("rag", "runners", "run.sh", "README.md"):
        assert (PROJECT_ROOT / must).exists(), f"{must} 가 없다 — 루트가 아니다: {PROJECT_ROOT}"


def test_boot_and_package_agree():
    # 세는 자리가 둘이다. 어긋나면 runner 와 패키지가 다른 루트를 보고 **조용히** 갈라진다
    sys.path.insert(0, str(REPO / "runners"))
    from _boot import ROOT
    assert ROOT == PROJECT_ROOT


def test_no_runner_computes_its_own_root():
    # 한 곳만 고치면 되게 하는 것이 요점이다. 새 runner 가 옛 관용구를 복사하면 여기서 걸린다
    offenders = [p.name for p in (REPO / "runners").glob("*.py")
                 if p.name != "_boot.py" and "parents[" in p.read_text()]
    assert not offenders, f"자기 깊이를 세는 runner: {offenders} — `from _boot import ROOT` 를 쓴다"


def test_no_package_module_computes_its_own_root():
    """🔴 **검사가 `runners/` 만 보고 있었다** `[실측 2026-09-17]`.

    `rag/contract/validate.py` 가 `parents[2]` 로 루트를 따로 세고 있었고
    주석엔 **앞 프로젝트 이름(`rag-kit`)** 까지 남아 있었다. 깊이가 마침 맞아서
    동작은 했지만 **정본이 둘**이었고, 파일이 옮겨지면 조용히 갈라진다.
    """
    offenders = [str(p.relative_to(REPO)) for p in (REPO / "rag").rglob("*.py")
                 if p.name != "paths.py" and "tests" not in p.parts
                 and "parents[" in p.read_text()]
    assert not offenders, (f"자기 깊이를 세는 패키지 모듈: {offenders} — "
                           f"`from rag.paths import PROJECT_ROOT` 를 쓴다")


def test_root_follows_the_copy(tmp_path: Path):
    """🔴 **portable 판정** — 다른 경로에 복사하면 루트도 **거기**를 가리켜야 한다.

    절대경로가 어딘가에 박혀 있으면 원본을 가리키고, 이 테스트가 그걸 잡는다.
    """
    dst = tmp_path / "elsewhere" / "pan-rag"
    dst.mkdir(parents=True)
    for item in ("rag", "runners"):
        shutil.copytree(REPO / item, dst / item,
                        ignore=shutil.ignore_patterns("__pycache__", "tests"))
    for f in ("run.sh", "README.md"):
        shutil.copy2(REPO / f, dst / f)

    probe = ("import sys; sys.path.insert(0, r'%s'); sys.path.insert(0, r'%s')\n"
             "from _boot import ROOT\n"
             "from rag.paths import PROJECT_ROOT\n"
             "print(ROOT); print(PROJECT_ROOT)") % (dst, dst / "runners")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    boot_root, pkg_root = (Path(x) for x in r.stdout.strip().splitlines())
    assert boot_root == dst, f"복사본인데 {boot_root} 를 가리킨다"
    assert pkg_root == dst, f"복사본인데 {pkg_root} 를 가리킨다"


@pytest.mark.parametrize("name", ["parts.py", "toy.py"])
def test_light_runners_import_clean(name: str):
    """의존성 없는 runner 는 **실제로 import 된다.** 소스 검사만으로는 못 잡는 것을 잡는다."""
    r = subprocess.run([sys.executable, str(REPO / "runners" / name), "--help"],
                       capture_output=True, text=True, cwd=REPO, timeout=60)
    # --help 를 안 받아도 좋다. **import 단계에서 죽지 않는 것**이 판정이다
    assert "ModuleNotFoundError" not in r.stderr, r.stderr[-400:]
    assert "Traceback" not in r.stderr or "argparse" in r.stderr, r.stderr[-400:]


def test_no_source_points_outside_the_repo():
    """🔴 **실증된 결함** `[2026-09-17]` — 러너 둘이 저장소 **밖** 절대경로를 박고 있었다:

        PARSED = Path("/Users/…/personal/study-rag/test2/data/parsed/databricks/native")

    두 가지가 동시에 깨진다 — ① **다른 기계에서 그냥 안 돈다**(배포물인데)
    ② **배포본에 남의 폴더 구조가 실린다.** 반출 검사는 코퍼스 패턴만 보므로 못 잡았다.

    ▲ `test_root_follows_the_copy` 도 못 잡았다 — 그건 루트 **해결**을 재지
    소스에 박힌 경로를 안 본다. **검사의 모집단이 또 좁았다.**
    """
    bad = []
    for sub in ("rag", "runners"):
        for f in (REPO / sub).rglob("*.py"):
            if "tests" in f.parts:
                continue                      # 이 파일이 예시로 그 문자열을 든다
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if "/Users/" in line or "/home/" in line:
                    bad.append(f"{f.relative_to(REPO)}:{i}")
    assert not bad, ("저장소 밖 절대경로: " + ", ".join(bad) +
                     " — 경로는 `_boot.ROOT`/`rag.paths` 기준 상대로 쓴다")
