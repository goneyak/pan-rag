"""README 가 **실행 계약**이므로 기계가 검사한다 (docs freshness · P0-0).

🔴 **왜 correctness 문제인가** `[2026-09-28]` — 이 kit 을 매일 읽는 사람이 낡은 문서·상태판을
믿고 **여섯 번** 틀린 판단을 했다: `parts` 의 거짓 적재 실패 2회 · `PARSING.md` §4① 의
낡은 스키마 인용 1회 · README 3건(죽은 Recipe · *"Source Snapshot 층 없음"* ·
*"representation 이 색인까지 간다"*). 받는 사람에게 README 는 **capability contract** 다.

여기서 잡는 것은 **기계가 확실히 아는 셋**이다:
  ① README 가 가리키는 저장소 경로가 실재하나
  ② README 가 소개하는 `./run.sh <명령>` 이 실제로 있나
  ④ README 가 가리키는 Recipe·example 이 **배포본에도** 있나 (`export-ignore` 로 빠지지 않나)

▲ **③ 구현 상태 ↔ registry 모순**과 **⑤ 인용한 schema 필드 존재**는 여기서 안 잡는다 —
자연어 판정이 섞여 오탐이 나고, 오탐이 나는 검사는 곧 안 보게 된다. 점진적으로 올린다.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RUN_SH = (ROOT / "run.sh").read_text(encoding="utf-8")


def _export_ignored() -> set[str]:
    """`.gitattributes` 의 `export-ignore` 경로 — **배포본에서 빠지는 것**."""
    ga = ROOT / ".gitattributes"
    if not ga.exists():
        return set()
    out = set()
    for line in ga.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "export-ignore" not in line:
            continue
        out.add(line.split()[0])
    return out


# ── ① 가리키는 경로가 실재하나 ────────────────────────────────────────────
#: 백틱 안의 저장소 경로처럼 보이는 것. 확장자가 있어야 파일로 본다 —
#: `corpus/` 같은 디렉터리나 `rag.parsers.html` 같은 모듈명을 파일로 오인하지 않는다
_PATHISH = re.compile(r"`([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|sh|md|json|yaml|yml|toml))`")

#: 문서는 `rag/`·`runners/` 를 생략하고 적는다 (예: `pipeline/spec.py` = `rag/pipeline/spec.py`).
#: 🔴 **이 후보를 안 두면 검사가 멀쩡한 경로를 "없다" 고 찍는다** — 실측 11건 오탐
_BASES = ("", "rag", "runners")


def _exists(rel: str) -> bool:
    return any((ROOT / b / rel).exists() for b in _BASES)


def _referenced_paths() -> set[str]:
    """README 가 *"지금 있다"* 고 주장하는 경로만.

    빼는 것 둘 —
    ▲ **취소선**(`~~`)은 폐기 표시라 존재 주장이 아니다.
    ▲ **같은 줄이 "없다" 고 말하는 것**도 주장이 아니다 (예: `pyproject.toml` 이 없다).
      🔴 이걸 안 빼면 *"없다고 적은 사실"* 을 결함으로 찍는다 — 검사가 문서를 거짓으로 만든다.
    """
    out = set()
    for line in README.splitlines():
        if "~~" in line or "없다" in line or "없음" in line:
            continue
        for m in _PATHISH.finditer(line):
            out.add(m.group(1))
    return out


def test_readme_paths_exist():
    """🔴 README 가 없는 파일을 가리키면 받는 사람이 **첫 걸음에서 막힌다**.

    🔴 **이 검사는 한 번 사라진 적이 있다** `[2026-09-28]` — 오탐을 줄이려고 범위를 좁히다가
    **함수 자체를 지웠고**, 그 뒤 `572 passed` 는 *"통과했다"* 가 아니라 *"검사가 없다"* 였다.
    배포본을 직접 풀어본 뒤에야 드러났다. ⇒ **검사를 좁힐 때 지워지지 않았는지 같이 본다.**
    """
    missing = sorted(p for p in _referenced_paths() if not _exists(p))
    assert not missing, (
        "README 가 없는 경로를 가리킨다 — 지우거나 실재하는 것으로 바꾼다: " + ", ".join(missing))


# ── ② 소개하는 명령이 실제로 있나 ────────────────────────────────────────
def _run_sh_subcommands() -> set[str]:
    """`run.sh` 의 `case` 분기 이름. **정본은 run.sh 다 — 목록을 복사하지 않는다.**"""
    out = set()
    for line in RUN_SH.splitlines():
        if (m := re.match(r"\s*([a-z0-9|_-]+)\)\s", line)):
            out.update(m.group(1).split("|"))
    return out - {"-h", "--help", "*"}


def test_readme_commands_exist():
    """🔴 `./run.sh dry`·`run`·`q` 는 **호출 대상이 없어 조용히 죽어 있었고** 제거됐다.

    문서가 없는 명령을 계속 안내하면 같은 일이 다시 난다.
    """
    cmds = _run_sh_subcommands()
    doc_cmds = {m.group(1) for m in re.finditer(r"\./run\.sh\s+([a-z0-9-]+)", README)}
    unknown = sorted(c for c in doc_cmds if c not in cmds)
    assert not unknown, (
        f"README 가 없는 명령을 안내한다: {unknown} · run.sh 에 있는 것: {sorted(cmds)}")


# ▲ **역방향 검사(`run.sh` 명령이 README·RUNBOOK 에 있나)는 넣지 않았다** —
# `run.sh` 의 usage 블록 자체가 그 문서이고, README 만 보면 **31건이 오탐**이었다 (실측).
# 🔴 자꾸 틀리는 검사는 곧 안 보게 된다. 여기서는 **기계가 확실히 아는 것만** 잡는다.


# ── ④ 배포본에도 있나 ────────────────────────────────────────────────────
def test_readme_does_not_point_at_export_ignored_files():
    """🔴 **실제로 밟은 사고다** `[2026-09-28]` — `recipes/econ-outlook-v1.json` 을
    죽은 참조라 `export-ignore` 했는데 README 가 *"첫 Recipe"* 로 계속 안내했다.
    **저장소에는 있고 배포본에는 없으니 로컬 검사로는 안 잡힌다.**
    """
    ignored = _export_ignored()
    hits = sorted(p for p in _referenced_paths() if p in ignored)
    assert not hits, (
        "README 가 배포본에서 빠지는 파일을 가리킨다 — 받는 사람에게는 없다: " + ", ".join(hits))


@pytest.mark.parametrize("doc", ["README.md", "RUNBOOK.md"])
def test_docs_do_not_claim_representation_is_wired(doc: str):
    """🔴 **거짓 계약 회귀 방지** — 표현·적격성이 색인 경로에 배선되기 전에
    *"풀렸다 (P-015)"* 를 다시 쓰면 안 된다. 배선하면 이 테스트를 **같이** 고친다.
    """
    text = (ROOT / doc).read_text(encoding="utf-8")
    for line in text.splitlines():
        # 🔴 **`~~` 를 폐기 표시로 읽으면 이 검사가 장식이 된다** `[실측 2026-09-28]` —
        # 이 표의 관례는 `~~옛 문제진술~~ **새 판정**` 이라 **취소선 뒤에 주장이 온다.**
        # 원래의 거짓 계약 줄이 정확히 그 모양이었고, `~~` 를 빼는 판으로는 **그걸 못 잡았다.**
        # ⇒ 판정 표시인 `✅` 만 본다. 정정 문구는 `🔴` 로 시작하므로 걸리지 않는다
        if "P-015" in line and "✅" in line:
            pytest.fail(f"{doc}: 표현→색인 배선이 아직 없는데 '풀렸다' 고 적혀 있다 — {line[:80]}")
