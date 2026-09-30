"""코퍼스 **정본** 로더의 계약 (`runners/_corpus.py`).

**무엇을 재는가** — 문서 목록을 *찾나* 이지 *맞게 찾나*가 아니다.
🔴 이 저장소에는 코퍼스 목록 정본이 **네 벌** 있었다
(`_corpus.DOCS` · `eval_run.EDITIONS` · `misread_audit.DOCS` · `export_elements.EDITIONS`).
서로 갈라지면 *"어느 판으로 잰 결과인가"* 를 알 수 없다.

▲ **실제 `corpus/` 에 기대지 않는다** — gitignore 라 갓 받은 배포본엔 없다.
`PARSED_DIR` 을 임시 폴더로 돌려 **계약만** 잰다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runners"))

import _corpus  # noqa: E402


def write_artifact(dirpath: Path, doc_id: str, *, headings: list[str],
                   merged_sources: list[str] | None = None) -> None:
    """최소 파싱본 하나. 🔴 **손으로 JSON 을 쓰지 않고 진짜 파서로 만든다** —
    손으로 쓰면 스키마가 바뀔 때 **픽스처만 조용히 낡는다** (처음 판이 실제로 그랬다).
    """
    import hashlib

    from rag.parsers.markdown import MarkdownParser
    from rag.schema.document import RawDocument

    md = dirpath / f"{doc_id}.md"
    md.write_text("\n\n".join(f"## {h}\n\n본문 {h}" for h in headings), encoding="utf-8")
    doc = RawDocument(
        document_id=doc_id, source_path=str(md), source_filename_raw=md.name,
        content_hash="sha256:" + hashlib.sha256(md.read_bytes()).hexdigest(),
        mime_type="text/markdown")
    art = MarkdownParser().parse(doc, md)
    if merged_sources is not None:
        # `pages_to_doc` 가 넣는 형태를 그대로 쓴다 — 쉼표로 이은 **파일명** 문자열.
        # 🔴 형태를 바꿔 쓰면 픽스처만 통과하고 실제 파싱본에서 안 걸린다
        art.parser_config[_corpus.MERGED_SOURCES_KEY] = ",".join(
            f"{d}{_corpus.SUFFIX}" for d in merged_sources)
        art.parser_config["merged_by"] = "pages_to_doc"
    (dirpath / f"{doc_id}{_corpus.SUFFIX}").write_text(
        art.model_dump_json(indent=1), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(_corpus, "PARSED_DIR", tmp_path)
    return tmp_path


def test_documents_are_discovered_not_declared(corpus):
    """🔴 **목록을 박지 않는다.** 앞 판은 `DOCS = ["2025-08", …]` 로 **앞 코퍼스 판본**을
    들고 있었고, 새 코퍼스를 넣어도 그 목록이 이겼다."""
    write_artifact(corpus, "doc-b", headings=["B"])
    write_artifact(corpus, "doc-a", headings=["A"])
    assert _corpus.documents() == ["doc-a", "doc-b"]      # 이름순 — 결정적이다


def test_default_document_is_the_first_found(corpus):
    """기본값이 **특정 판본 이름**이면 새 코퍼스에서 곧장 깨진다.
    앞 판은 5개 러너가 `"2026-08"` 을 기본값으로 박고 있었다."""
    write_artifact(corpus, "zz", headings=["Z"])
    write_artifact(corpus, "aa", headings=["A"])
    assert _corpus.default_document() == "aa"


def test_empty_corpus_raises_instead_of_returning_nothing(corpus):
    """🔴 **빈 목록을 조용히 돌려주지 않는다** — 그러면 모든 측정이
    *"0건인데 통과"* 로 나오고 아무도 못 알아챈다."""
    with pytest.raises(_corpus.CorpusEmpty, match="파싱본이 없다"):
        _corpus.documents()


def test_missing_folder_is_not_an_empty_corpus(corpus, monkeypatch):
    """폴더가 아예 없는 것(갓 받은 배포본)도 **터진다.** 조용한 0건이 되면 안 된다."""
    monkeypatch.setattr(_corpus, "PARSED_DIR", corpus / "없는폴더")
    with pytest.raises(_corpus.CorpusEmpty):
        _corpus.documents()


def test_unknown_document_says_what_exists(corpus):
    """🔴 *"없다"* 만 말하면 다음 사람이 오타인지 미생성인지 모른다."""
    write_artifact(corpus, "doc-a", headings=["A"])
    with pytest.raises(FileNotFoundError, match="doc-a"):
        _corpus.path_of("doc-z")


def test_failed_artifact_is_not_read_as_success(corpus):
    """🔴 실패로 기록된 파싱본을 성공처럼 읽으면 **빈 결과가 정상으로 보인다.**"""
    write_artifact(corpus, "bad", headings=["A"])
    p = corpus / f"bad{_corpus.SUFFIX}"
    d = json.loads(p.read_text(encoding="utf-8"))
    # ▲ `raw_pages`·`raw_units` 도 비운다 — 스키마가 *"status=failed 인데 raw_pages 가 있다"* 를
    # **이미 막는다.** 그 관문이 내 가정보다 강했다 (처음 판은 그걸 모르고 썼다)
    d["status"], d["error"], d["raw_pages"], d["raw_units"], d["outline"] = "failed", "파서가 죽었다", [], [], []
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="파싱 실패"):
        _corpus.load_artifact("bad")


def test_structure_comes_from_the_artifact_not_the_original(corpus):
    """🔴 **원본을 다시 열지 않는다** (P-012). 앞 판은 `find_pdf()` 로 PDF 북마크를 읽어서
    **PDF 가 아닌 코퍼스에서는 구조가 통째로 없었다.**"""
    write_artifact(corpus, "doc-a", headings=["1. 개요", "2. 사양"])
    st = _corpus.load_structure("doc-a")
    titles = [n.title for n in st.nodes if n.title]
    assert titles == ["1. 개요", "2. 사양"]                # 파싱본의 outline 이 그대로 온다


# ── 파싱본 낡음 탐지 (P-024 의 절반) ────────────────────────────────────
def test_parser_drift_detects_a_version_bump(corpus, monkeypatch):
    """🔴 **실증된 결함** `[2026-09-17]` — `kettle-m*` 파싱본이 `'## 3. 주의사항'` 을
    들고 있었다. P-012 가 파서에서 고친 버그인데 파싱본은 그 **이전** 것이었고,
    구조 매칭이 **22%** 로 나왔다(같은 문서가 `toy` 에서는 100%). 낡은 줄 알 방법이 없었다.

    ▲ **이게 잡는 것은 절반이다** — `parser_version` 을 **올렸을 때만** 걸린다.
    로직을 고치고 판을 안 올리면 여기도 못 잡는다. 그 규율은 사람 몫이다.
    """
    from rag import registry
    from rag.parsers.markdown import MarkdownParser

    registry.load_builtins()
    write_artifact(corpus, "doc-a", headings=["A"])
    art = _corpus.load_artifact("doc-a", warn_drift=False)
    assert _corpus.parser_drift(art) is None              # 같은 판이면 조용하다

    monkeypatch.setattr(MarkdownParser, "parser_version", "9")
    why = _corpus.parser_drift(art)
    assert why and "파서 판이 다르다" in why and "v9" in why


def test_unregistered_parser_is_not_called_missing(corpus):
    """🔴 **거짓 진단이었다** `[2026-09-17]` — 첫 판이 *"파서가 없다"* 고 단정했는데,
    `databricks` 파서는 **있고 SDK 가 없어 안 올라온 것**이었다.
    *미구현* 과 *설치 안 됨* 은 다음 수가 다르다 — `parts` 가 가르려던 바로 그 구분이다.
    """
    from rag import registry

    registry.load_builtins()
    write_artifact(corpus, "doc-a", headings=["A"])
    art = _corpus.load_artifact("doc-a", warn_drift=False)
    art = art.model_copy(update={"parser_id": "아무도-안-만든-파서"})
    why = _corpus.parser_drift(art)
    assert why and "등록돼 있지 않다" in why
    assert "없다 —" not in why                            # 단정하지 않는다
    assert "parts" in why                                 # 가르는 도구를 가리킨다


def test_optional_parser_failure_is_recorded_not_swallowed():
    """🔴 `rag/parsers/__init__.py` 가 *"사유는 registry 가 남긴다"* 고 적어두고
    **`pass` 로 삼키고 있었다.** 머리말이 사실이 아니었고, 그래서 위 거짓 진단이 나왔다."""
    from rag import registry

    registry.load_builtins()
    # 무거운 파서가 못 올라왔다면 **사유가 남아 있어야** 한다.
    # 올라왔다면 이 테스트는 해당 없음 — 그 사실도 명시적으로 통과시킨다
    avail = registry.available("parser")["parser"]
    if "databricks" not in avail:
        assert any("databricks" in k for k in registry.unavailable), \
            "무거운 파서가 안 올라왔는데 사유가 어디에도 없다 — 삼킨 것이다"


# ── 합친 문서와 그 부품 ────────────────────────────────────────────────
# 🔴 **왜 여기 있나** `[실측 2026-09-18]` — `corpus/parsed/` 에 합친 문서 1개와 부분
# 슬라이드 5개가 같이 있었고 `documents()` 가 6개를 돌려줬다. 소비자 4곳이 전부 두 번 셌다:
# `export_elements`(재료 두 벌) · `eval_run.EDITIONS`(평가 모집단) ·
# `misread_audit`·`section_match_audit`(**§2 게이트 분모**).
# **이 계약을 재는 테스트가 없어서** 구조를 고쳐도 353개가 그대로 통과했다.


def test_parts_of_a_merged_document_are_not_counted_twice(corpus):
    """🔴 **분모가 두 배가 되면 게이트가 조용히 거짓이 된다.**
    합친 문서가 `merged_sources` 로 자기 부품을 선언하면 부품은 본선에서 빠진다."""
    write_artifact(corpus, "whole", headings=["A", "B"],
                   merged_sources=["part-1", "part-2"])
    write_artifact(corpus, "part-1", headings=["A"])
    write_artifact(corpus, "part-2", headings=["B"])
    assert _corpus.documents() == ["whole"]
    assert _corpus.default_document() == "whole"


def test_parts_are_reachable_on_purpose(corpus):
    """부품을 **일부러** 보려는 경로가 막히면 안 된다 — 파서 비교가 거기서 돈다."""
    write_artifact(corpus, "whole", headings=["A"], merged_sources=["part-1"])
    write_artifact(corpus, "part-1", headings=["A"])
    assert _corpus.documents(include_derived=True) == ["part-1", "whole"]   # 이름순
    assert _corpus.derived_documents() == {"part-1"}
    assert _corpus.merged_sources_map() == {"whole": ["part-1"]}


def test_nothing_is_dropped_without_a_merged_document(corpus):
    """🔴 **합친 문서가 없으면 아무것도 안 빠진다** — 이름이 비슷하다고 빼면
    `_s06` 같은 접미로 추측하는 것이고, `parse.py` 가 막아둔 것을 다시 하는 것이다."""
    write_artifact(corpus, "doc_s06", headings=["A"])
    write_artifact(corpus, "doc_s07", headings=["B"])
    assert _corpus.documents() == ["doc_s06", "doc_s07"]
    assert _corpus.derived_documents() == set()


def test_a_part_listed_but_absent_is_not_invented(corpus):
    """`merged_sources` 에 적혔지만 **파싱본이 없는** 부품은 목록에 끼어들지 않는다 —
    선언이 곧 존재가 되면 `documents()` 가 없는 파일을 가리킨다."""
    write_artifact(corpus, "whole", headings=["A"], merged_sources=["gone"])
    assert _corpus.documents() == ["whole"]
    assert _corpus.derived_documents() == set()      # 실재하는 것만


def test_all_parts_and_no_whole_raises_instead_of_emptying(corpus):
    """🔴 **본선이 0개면 조용히 빈 목록을 돌려주지 않는다** — 그러면 모든 측정이
    *"0건인데 통과"* 가 된다. `CorpusEmpty` 와 같은 병이라 같은 예외로 터진다."""
    # 서로를 부품으로 지목하는 병든 코퍼스 — 실수로 만들 수 있다
    write_artifact(corpus, "a", headings=["A"], merged_sources=["b"])
    write_artifact(corpus, "b", headings=["B"], merged_sources=["a"])
    with pytest.raises(_corpus.CorpusEmpty, match="전부 다른 문서의 부품"):
        _corpus.documents()
