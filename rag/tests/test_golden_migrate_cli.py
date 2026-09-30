"""`golden_migrate` CLI 계약 (P-070 후속 · 2026-09-29) — **frozen 12 를 섞거나 덮어쓰지 않고** heldout 을 만든다.

전엔 `--dev` 가 필수였고 `--out` 기본이 `corpus/golden/cases.migrated.jsonl`(frozen 12) 이라 heldout 만 넣을
길이 없었고 실행 한 번에 정본이 덮였다. 지금 계약: `--dev`/`--test` 하나 이상 · `--out` 필수 · 있는 out 은
`--overwrite` 없이 fail. 문항 내용 검증은 다른 테스트 몫이다 — 여기는 **인자 계약만** 본다.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "runners" / "golden_migrate.py"
FROZEN = REPO / "corpus" / "golden" / "cases.migrated.jsonl"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CLI), *args], cwd=REPO, capture_output=True, text=True)


@pytest.fixture
def v3(tmp_path):
    """v3 형식 문항 하나 — 내용은 계약을 통과하지 않아도 된다(인자 계약만 본다)."""
    p = tmp_path / "in.jsonl"
    p.write_text(json.dumps({"id": "H01", "q": "x", "type": "table-lookup", "answerable": False,
                             "answer": "", "gold_docs": [], "gold_anchors": [], "gold_spans": [],
                             "status": "draft", "difficulty": "easy", "judge_criteria": ""}) + "\n",
                 encoding="utf-8")
    return p


def test_out_is_required(v3, tmp_path):
    r = _run("--test", str(v3))
    assert r.returncode != 0 and "--out" in (r.stderr + r.stdout)


def test_needs_dev_or_test(v3, tmp_path):
    r = _run("--out", str(tmp_path / "o.jsonl"))
    assert r.returncode != 0 and "--dev 또는 --test" in (r.stderr + r.stdout)


def test_test_only_is_enough(v3, tmp_path):
    out = tmp_path / "heldout.jsonl"
    r = _run("--test", str(v3), "--out", str(out))
    assert "--dev" not in r.stderr                    # 인자 계약에서 막히지 않는다
    assert out.exists() or "FAIL" in r.stdout          # 내용 검증에서 걸릴 수는 있다


def test_dev_only_is_enough(v3, tmp_path):
    out = tmp_path / "dev.jsonl"
    r = _run("--dev", str(v3), "--out", str(out))
    assert "--dev 또는 --test" not in (r.stderr + r.stdout)


def test_existing_out_is_not_overwritten_without_flag(v3, tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("keep\n", encoding="utf-8")
    r = _run("--test", str(v3), "--out", str(out))
    assert r.returncode != 0 and "--overwrite" in (r.stderr + r.stdout)
    assert out.read_text(encoding="utf-8") == "keep\n"


def test_frozen_file_is_never_the_default_target(v3, tmp_path):
    """기본 --out 이 없으니 frozen 파일은 명시하지 않는 한 안 건드린다."""
    before = FROZEN.read_bytes() if FROZEN.exists() else None
    _run("--test", str(v3), "--out", str(tmp_path / "x.jsonl"))
    assert (FROZEN.read_bytes() if FROZEN.exists() else None) == before
