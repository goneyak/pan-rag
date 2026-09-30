"""결합 스캐너의 **거짓 양성 규칙**을 고정한다.

🔴 **진단 도구가 거짓 수를 내면 없느니만 못하다.** 이 스캐너도 만들면서 네 번 틀렸다
`[실측 2026-09-17]` — 자기 패키지 재수출(14건) · 예외 클래스 · 포맷 어댑터의 자기 포맷 ·
dict 키로 쓰인 `"source"`. 전부 **그럴듯해서** 안 걸렸다.

여기서 막지 않으면 다음 사람이 규칙을 되돌리고 같은 거짓 수를 본다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners"))
coupling = pytest.importorskip("coupling")


def kinds(src: str, tmp_path: Path, name: str = "rag/x/y.py") -> list[str]:
    p = ROOT / name                       # 경로가 판정에 쓰이므로 실제 위치로 만든다
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src, encoding="utf-8")
    try:
        return [k for k, _l, _w in coupling.scan(p)]
    finally:
        p.unlink()
        if not any(p.parent.iterdir()):
            p.parent.rmdir()


def test_real_coupling_is_caught(tmp_path):
    src = ('DOCS = ["2025-08", "2026-02"]\n'
           'SRC = "source"\n'
           'if f.axis == "edition":\n    pass\n')
    got = kinds(src, tmp_path)
    assert got.count("판본") == 2 and "경로" in got and "축이름" in got


def test_docstring_mentions_are_not_coupling(tmp_path):
    # 결합을 **설명하는** 문장이 결합으로 잡히면 문서를 쓸수록 수가 는다
    src = '"""앞 코퍼스는 2026-08 판본이고 source/ 에 있었다. pdf 전용이었다."""\n'
    assert kinds(src, tmp_path) == []


def test_own_package_reexport_is_not_coupling(tmp_path):
    # `rag/embedders/__init__.py` 가 자기 모듈을 재수출하는 것은 정상이다
    src = "from rag.embedders.flag import FlagEmbedder\n"
    assert kinds(src, tmp_path, "rag/embedders/_probe.py") == []


def test_cross_package_part_import_is_coupling(tmp_path):
    # 다른 패키지의 **구체 부품**을 직접 가져오면 교체가 막힌다
    src = "from rag.retrievers import BM25Retriever\n"
    assert kinds(src, tmp_path, "rag/pipeline/_probe.py") == ["부품직결"]


def test_format_adapter_may_know_its_format(tmp_path):
    # 🔴 `profilers/pdf.py` 가 "pdf" 를 아는 것은 **어댑터의 일**이다
    assert kinds('SUF = ".pdf"\n', tmp_path, "rag/profilers/pdf_probe.py") == []
    # 반대로 코어가 알면 결합이다
    assert kinds('SUF = ".pdf"\n', tmp_path, "rag/schema/_probe.py") == ["포맷"]


def test_dict_key_named_source_is_not_a_path(tmp_path):
    assert kinds('cfg = {"source": name}\n', tmp_path) == []


def test_axis_compat_layer_is_not_coupling(tmp_path):
    """🔴 **결합을 푸는 코드와 하는 코드는 다르다.**

    `FacetedModel` 이 `edition` ↔ `facets["edition"]` 을 잇는 자리라 리터럴이 여럿 나온다.
    그걸 세면 **일반화할수록 결합 수가 는다** (실측: 4 → 9).
    """
    p = ROOT / "rag/schema/document.py"
    got = [k for k, _l, _w in coupling.scan(p)]
    assert "축이름" not in got, "축 호환 계층의 정본을 결합으로 세고 있다"


def test_class_name_is_not_a_format_claim(tmp_path):
    assert kinds('__all__ = ["PdfProfiler"]\n', tmp_path) == []
