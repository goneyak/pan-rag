"""`./run.sh parse` 의 CLI 계약 — **기존 파싱본을 덮어쓰지 않는다** (P0-4a L1).

🔴 왜 이게 계약인가 — databricks(ai_parse_document) 파싱본은 **비결정적**이라 다시 만들 수 없다
(RUNBOOK §0 실측 · P-008). 전에는 `parse.py` 가 `{doc}.parsed.json` 을 존재 확인 없이
`write_text` 했다. 같은 원본에 두 번째 파서를 돌리는 순간 원본 파싱본이 사라지는 구조였고,
그게 두 번째 레인을 만들 수 없던 물리적 이유다. 지금 규칙:

  · 파싱본이 있으면 **채택**한다 — 파서를 돌리지 않고 그 사실을 stdout 에 찍는다 (exit 0)
  · 다시 만들려면 `--overwrite` 를 **명시**한다 (결정적 파서의 재생성 경로)

▲ 실패로 기록된 파싱본은 채택하지 않는다 — `parse.py` 는 FAILED 를 파일로 남기지 않지만,
남아 있다면 그건 결과가 아니라 결함이고 다시 시도하는 게 맞다.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PARSE = REPO / "runners" / "parse.py"


def _toy_md() -> Path:
    md = next(iter(sorted((REPO / "corpus.toy").rglob("*.md"))), None)
    if md is None:
        pytest.skip("corpus.toy 에 마크다운이 없다")
    return md


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(PARSE), *args], cwd=REPO,
                          capture_output=True, text=True)


def test_second_run_adopts_existing_and_keeps_bytes(tmp_path):
    md = _toy_md()
    out = tmp_path / "parsed"
    first = _run(str(md), "--out", str(out))
    assert first.returncode == 0, first.stdout + first.stderr
    dst = next(iter(sorted(out.glob("*.parsed.json"))))
    before = dst.read_bytes()

    second = _run(str(md), "--out", str(out))
    assert second.returncode == 0, second.stdout + second.stderr
    # 🔴 채택은 **말해야 한다** — 조용히 건너뛰면 "다시 파싱했다" 와 구분이 안 된다
    assert "채택" in second.stdout, second.stdout
    assert "parser=" in second.stdout          # 어느 파서의 파싱본을 채택했는지
    assert dst.read_bytes() == before          # 한 바이트도 안 바뀐다


def test_overwrite_flag_is_the_only_way_to_rewrite(tmp_path):
    md = _toy_md()
    out = tmp_path / "parsed"
    assert _run(str(md), "--out", str(out)).returncode == 0
    dst = next(iter(sorted(out.glob("*.parsed.json"))))
    # 파일을 일부러 망가뜨려 "다시 썼는지" 를 바이트로 판정한다
    dst.write_text(json.dumps({"document_id": "tampered"}), encoding="utf-8")

    # 🔴 파싱본이 아닌 파일이 그 자리에 있으면 **선다** — 무엇인지 모르는 것을 지우지 않는다
    kept = _run(str(md), "--out", str(out))
    assert kept.returncode == 1, kept.stdout
    assert "파싱본이 아닌" in kept.stdout
    assert json.loads(dst.read_text(encoding="utf-8")) == {"document_id": "tampered"}, \
        "--overwrite 없이 다시 썼다"

    rewritten = _run(str(md), "--out", str(out), "--overwrite")
    assert rewritten.returncode == 0, rewritten.stdout + rewritten.stderr
    assert "덮어" in rewritten.stdout
    assert json.loads(dst.read_text(encoding="utf-8")).get("document_id") != "tampered"


def test_failed_record_is_not_adopted(tmp_path):
    """실패로 기록된 파일은 결과가 아니다 — 채택하지 않고 다시 시도한다."""
    md = _toy_md()
    out = tmp_path / "parsed"
    out.mkdir()
    dst = out / f"{md.stem}.parsed.json"
    # 스키마에 맞는 **실패 기록** — 파싱본이 아닌 파일(invalid)과 다른 사건이다
    dst.write_text(json.dumps({
        "parsed_id": f"{md.stem}::x::v1", "document_id": md.stem, "parser_id": "x",
        "parser_version": "1", "status": "failed", "error": "boom"}), encoding="utf-8")
    r = _run(str(md), "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "채택(기존 파싱본" not in r.stdout      # 채택 표식은 이 문구 하나다
    assert "다시 시도" in r.stdout
    assert json.loads(dst.read_text(encoding="utf-8")).get("status") != "failed"


def test_invalid_file_in_slot_stops_loudly(tmp_path):
    """파싱본 자리에 파싱본이 아닌 파일 — 채택도 덮어쓰기도 아니고 **선다**."""
    md = _toy_md()
    out = tmp_path / "parsed"
    out.mkdir()
    dst = out / f"{md.stem}.parsed.json"
    dst.write_text("not json at all", encoding="utf-8")
    r = _run(str(md), "--out", str(out))
    assert r.returncode == 1
    assert "파싱본이 아닌" in r.stdout
    assert dst.read_text(encoding="utf-8") == "not json at all"


# ── P0-4a L4 — chain 실행 · 레인 파일 · fallback_chain 은 실적 ─────────────────────────────
sys.path.insert(0, str(REPO / "runners"))
import parse as parse_mod  # noqa: E402

from rag.schema.document import ParsedArtifact, ParserStatus, RawDocument, RawPage, ParsedBlock  # noqa: E402


class _Fake:
    """can_parse 와 parse 만 있는 가짜 파서 — chain 의 분기(건너뜀·실패·성공)를 밟기 위한 것."""
    def __init__(self, name, *, can=True, fail=False):
        self.name, self.can, self.fail = name, can, fail
        self.calls = 0

    def can_parse(self, doc):
        return self.can

    def parse(self, doc, path):
        self.calls += 1
        if self.fail:
            return ParsedArtifact(parsed_id=f"{doc.document_id}::{self.name}::v1", document_id=doc.document_id,
                                  parser_id=self.name, parser_version="1", status=ParserStatus.FAILED,
                                  error=f"{self.name} boom")
        return ParsedArtifact(parsed_id=f"{doc.document_id}::{self.name}::v1", document_id=doc.document_id,
                              parser_id=self.name, parser_version="1", status=ParserStatus.OK,
                              raw_pages=[RawPage(page_no=1, blocks=[ParsedBlock(block_type="text", text="x")])])


def _rawdoc():
    return RawDocument(document_id="D", source_path="D.md", source_filename_raw="D.md",
                       content_hash="sha256:" + "0" * 64, mime_type="text/markdown")


def test_chain_skips_cannot_parse_records_failures_and_adopts_first_success():
    a, b, c = _Fake("a", can=False), _Fake("b", fail=True), _Fake("c")
    name, art, errors = parse_mod.run_chain(_rawdoc(), Path("D.md"), [("a", a), ("b", b), ("c", c)])
    assert name == "c" and art.parser_id == "c"
    assert a.calls == 0                              # 맡을 수 없는 파서는 돌리지 않는다
    assert art.fallback_chain == ["b", "c"]          # 🔴 **실제로 돌린 것만**, 채택이 마지막 — 계획이 아니라 실적
    assert errors == [("b", "b boom")]               # 실패 원문이 남는다


def test_chain_stops_at_first_success_and_does_not_run_the_rest():
    a, b = _Fake("a"), _Fake("b")
    name, art, _ = parse_mod.run_chain(_rawdoc(), Path("D.md"), [("a", a), ("b", b)])
    assert name == "a" and b.calls == 0 and art.fallback_chain == ["a"]


def test_chain_exhausted_raises_with_every_error():
    a, b = _Fake("a", fail=True), _Fake("b", fail=True)
    with pytest.raises(parse_mod.ChainExhausted) as e:
        parse_mod.run_chain(_rawdoc(), Path("D.md"), [("a", a), ("b", b)])
    assert e.value.errors == [("a", "a boom"), ("b", "b boom")]


def test_chain_with_nobody_able_returns_none():
    assert parse_mod.run_chain(_rawdoc(), Path("D.md"), [("a", _Fake("a", can=False))]) is None


def test_cli_unregistered_parser_in_chain_stops_before_running(tmp_path):
    """chain 에 없는 파서(예: EXAMPLE.yaml 의 pypdf)가 있으면 **아무것도 돌리기 전에** 선다."""
    md = _toy_md()
    out = tmp_path / "parsed"
    r = _run(str(md), "--out", str(out), "--chain", "pypdf,markdown")
    assert r.returncode == 1, r.stdout
    assert "pypdf" in r.stdout and "등록" in r.stdout
    assert not out.exists() or not list(out.glob("*.parsed.json"))


def test_cli_chain_records_only_parsers_that_ran(tmp_path):
    """`html` 은 .md 를 맡지 않아 건너뛴다 → fallback_chain 은 ["markdown"] 하나."""
    md = _toy_md()
    out = tmp_path / "parsed"
    r = _run(str(md), "--out", str(out), "--chain", "html,markdown")
    if r.returncode != 0 and "html" in r.stdout and "등록" in r.stdout:
        pytest.skip("이 환경에 html 파서(bs4)가 안 올라왔다")
    assert r.returncode == 0, r.stdout + r.stderr
    art = json.loads(next(iter(out.glob("*.parsed.json"))).read_text(encoding="utf-8"))
    assert art["fallback_chain"] == ["markdown"]


def test_cli_lane_writes_lane_file_and_adopts_it_next_time(tmp_path):
    """두 번째 레인은 `{doc}-{lane}.parsed.json` — 이 코퍼스의 `-r2` 선례와 같은 규약."""
    md = _toy_md()
    out = tmp_path / "parsed"
    r = _run(str(md), "--out", str(out), "--lane", "alt")
    assert r.returncode == 0, r.stdout + r.stderr
    lane_file = out / f"{md.stem}-alt.parsed.json"
    assert lane_file.is_file()
    assert not (out / f"{md.stem}.parsed.json").exists()      # 본선 자리는 건드리지 않는다
    again = _run(str(md), "--out", str(out), "--lane", "alt")
    assert "채택(기존 파싱본" in again.stdout


def test_cli_parser_and_chain_are_mutually_exclusive(tmp_path):
    md = _toy_md()
    r = _run(str(md), "--out", str(tmp_path), "--parser", "markdown", "--chain", "markdown")
    assert r.returncode != 0


# ── stale 채택 금지 — 파싱본은 **그 원본에서** 만들어진 것이어야 채택된다 (2026-09-29 · 사용자 실측) ──────────
def test_changed_source_is_not_adopted_and_not_overwritten(tmp_path):
    """`a.md` 내용을 바꿔 다시 parse 했더니 옛 파싱본을 채택했다 — 다른 원본의 파싱본을 조용히 재사용하는 correctness bug."""
    md = tmp_path / "a.md"; md.write_text("# t\n\nold text\n", encoding="utf-8")
    out = tmp_path / "parsed"
    assert _run(str(md), "--out", str(out)).returncode == 0
    dst = out / "a.parsed.json"; before = dst.read_bytes()
    md.write_text("# t\n\nNEW CONTENT 999\n", encoding="utf-8")
    r = _run(str(md), "--out", str(out))
    assert r.returncode == 1, r.stdout
    assert "원본이 다르다" in r.stdout and "채택(기존 파싱본" not in r.stdout
    assert dst.read_bytes() == before                    # 자동 덮어쓰기도 없다
    r2 = _run(str(md), "--out", str(out), "--overwrite")  # 명시하면 다시 만든다
    assert r2.returncode == 0 and b"NEW CONTENT 999" in dst.read_bytes()


def test_same_stem_different_document_is_not_adopted(tmp_path):
    """`sample.md` 뒤 `sample.html` — stem 이 같아 md 파싱본을 채택했다. 원본 해시가 다르니 선다."""
    md = tmp_path / "sample.md"; md.write_text("# a\n\nalpha\n", encoding="utf-8")
    html = tmp_path / "sample.html"; html.write_text("<html><body><p>beta</p></body></html>", encoding="utf-8")
    out = tmp_path / "parsed"
    assert _run(str(md), "--out", str(out)).returncode == 0
    r = _run(str(html), "--out", str(out))
    if "등록" in r.stdout and "html" in r.stdout:
        pytest.skip("이 환경에 html 파서(bs4)가 안 올라왔다")
    assert r.returncode == 1 and "원본이 다르다" in r.stdout
    assert json.loads((out / "sample.parsed.json").read_text(encoding="utf-8"))["parser_id"] == "markdown"


def test_unchanged_source_is_adopted_and_hash_is_recorded(tmp_path):
    md = _toy_md(); out = tmp_path / "parsed"
    assert _run(str(md), "--out", str(out)).returncode == 0
    art = json.loads(next(iter(out.glob("*.parsed.json"))).read_text(encoding="utf-8"))
    assert art["source_content_hash"].startswith("sha256:") and art["source_filename"] == md.name
    assert "채택(기존 파싱본" in _run(str(md), "--out", str(out)).stdout


def test_legacy_artifact_without_hash_is_adopted_loudly(tmp_path):
    """옛 파싱본(해시 없음 · R4 전부)은 재파싱 금지(P-008)라 채택하되 **대조 불가**를 말한다."""
    md = _toy_md(); out = tmp_path / "parsed"; out.mkdir()
    dst = out / f"{md.stem}.parsed.json"
    dst.write_text(json.dumps({"parsed_id": f"{md.stem}::x::v1", "document_id": md.stem, "parser_id": "x",
                               "parser_version": "1", "status": "ok",
                               "raw_pages": [{"page_no": 1, "text": "t"}]}), encoding="utf-8")
    r = _run(str(md), "--out", str(out))
    assert r.returncode == 0 and "채택(기존 파싱본" in r.stdout and "대조 불가" in r.stdout
