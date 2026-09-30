"""층 0.5 — 문서 프로파일. **재기만 한다. 고르지 않는다.**

`RUNBOOK.md` §1 이 "코퍼스 프로파일" 을 단계로 두고 게이트까지 정했는데
(*"기계용 프로파일이 있다"*) 그 산출물을 만들 코드가 없었다 `[실측 2026-09-16]`.

여기가 지키는 것 — **모르는 것을 추측해서 채우지 않는다.** `None`(못 잼)과
`0`(재었고 없음)은 다른 사실이고, 그 차이가 어댑터 선택을 가른다.
"""
from __future__ import annotations

import pytest

from rag.schema.profile import DocumentProfile

pypdf = pytest.importorskip("pypdf")


def test_none_and_zero_are_different_facts():
    # "못 셌다" 와 "세었고 없다" 를 같은 값으로 두면 프로파일이 거짓말을 한다
    a = DocumentProfile(document_id="d", fmt="pdf", size_bytes=1, unit_count=None)
    b = DocumentProfile(document_id="d", fmt="pdf", size_bytes=1, unit_count=0)
    assert a.unit_count is None and b.unit_count == 0


def test_empty_units_cannot_exceed_total():
    # 둘 중 하나를 잘못 센 것이다. 조용히 통과시키면 비율이 거짓이 된다
    with pytest.raises(ValueError, match="빈 단위"):
        DocumentProfile(document_id="d", fmt="pdf", size_bytes=1,
                        unit_count=3, empty_text_units=4)


def _blank_pdf(path, pages: int):
    w = pypdf.PdfWriter()
    for _ in range(pages):
        w.add_blank_page(width=200, height=200)
    with open(path, "wb") as f:
        w.write(f)
    return path


def test_pdf_profiler_measures_without_parsing(tmp_path):
    """🔴 **북마크 유무가 어댑터 선택을 가른다** — 그 한 줄을 반드시 낸다."""
    from rag import registry
    registry.load_builtins()
    pdf = _blank_pdf(tmp_path / "x.pdf", 3)

    p = registry.get("profiler", "pdf")()
    assert p.can_profile(pdf) and not p.can_profile(tmp_path / "x.md")

    prof = p.profile(pdf, "x")
    assert prof.fmt == "pdf" and prof.unit == "page"
    assert prof.unit_count == 3
    # 빈 페이지만 있는 PDF — **텍스트가 없다는 것도 사실이다**
    assert prof.has_text_layer is False
    assert prof.empty_text_units == 3
    assert prof.has_native_outline is False, "북마크 유무를 안 내면 어댑터를 못 고른다"
    assert prof.size_bytes > 0


def test_profile_is_machine_readable(tmp_path):
    """RUNBOOK §1 게이트 — 기계가 읽을 수 있어야 한다."""
    import json
    from rag import registry
    registry.load_builtins()
    prof = registry.get("profiler", "pdf")().profile(_blank_pdf(tmp_path / "y.pdf", 1), "y")
    back = DocumentProfile.model_validate(json.loads(json.dumps(prof.model_dump(mode="json"))))
    assert back == prof
