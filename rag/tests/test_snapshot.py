"""층 0 계약 — **"같은 코퍼스" 가 실제로 못박히나** (RUNBOOK §0).

여기서 재는 것은 셋이다.
  ① **id 를 손으로 바꿔 끼울 수 없다** — 내용에서 파생되고 검증된다
  ② **정하지 않은 민감도가 통과하지 못한다** — 빈 문장 · 고객사인데 침묵
  ③ **같은 코퍼스는 같은 id** — 파일을 넘긴 순서가 id 를 바꾸지 않는다
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from rag.schema.snapshot import (Governance, Sensitivity, SourceFile,
                                 SourceSnapshot, derive_snapshot_id, file_hash)

ZERO = "sha256:" + "0" * 64


def _files(*pairs: tuple[str, bytes]) -> list[SourceFile]:
    return [SourceFile(source_id=sid, path=f"docs/{sid}", content_hash=file_hash(b), bytes=len(b))
            for sid, b in pairs]


def _gov(**kw) -> Governance:
    base = dict(sensitivity=Sensitivity.PUBLIC, external_llm_allowed=False,
                statement="공개 문서다", decided_by="tester", decided_at=date(2026, 9, 18))
    base.update(kw)
    return Governance(**base)


def _snap(files: list[SourceFile], **kw) -> SourceSnapshot:
    return SourceSnapshot(
        source_snapshot_id=kw.pop("source_snapshot_id", derive_snapshot_id(files)),
        corpus_version=kw.pop("corpus_version", "v1"),
        acquisition_timestamp=datetime(2026, 9, 18, tzinfo=timezone.utc),
        files=files, governance=kw.pop("governance", _gov()))


# ── ① id 는 내용이 정한다 ────────────────────────────────────────────────
def test_snapshot_id_is_derived_from_content_not_declared():
    """🔴 id 를 손으로 박으면 **그 자리에서** 터진다 — 사후 감사로 때우면 이미 늦다."""
    f = _files(("a", b"alpha"))
    with pytest.raises(ValidationError, match="내용과 안 맞는다"):
        _snap(f, source_snapshot_id=ZERO)


def test_changing_one_byte_changes_the_snapshot_id():
    """**파일명이 같아도 내용이 다르면 다른 코퍼스다.**"""
    assert derive_snapshot_id(_files(("a", b"alpha"))) \
        != derive_snapshot_id(_files(("a", b"alphb")))


def test_file_order_does_not_change_the_id():
    """넘긴 순서가 id 를 바꾸면 **같은 코퍼스가 두 id 를 갖는다.**"""
    a, b = ("a", b"alpha"), ("b", b"beta")
    assert derive_snapshot_id(_files(a, b)) == derive_snapshot_id(_files(b, a))


def test_same_content_under_a_different_name_is_a_different_corpus():
    """내용이 같고 이름만 다른 두 코퍼스는 **다른 코퍼스**다 — id 에 source_id 가 든다."""
    assert derive_snapshot_id(_files(("a", b"x"))) != derive_snapshot_id(_files(("b", b"x")))


def test_duplicate_source_id_is_rejected():
    same = _files(("a", b"x")) + _files(("a", b"y"))
    with pytest.raises(ValidationError, match="중복"):
        _snap(same)


# ── ② 정하지 않은 민감도는 통과하지 못한다 ──────────────────────────────
def test_empty_statement_is_rejected():
    """🔴 *"정하지 않았다"* 를 통과시키지 않는 것이 이 층의 일이다."""
    with pytest.raises(ValidationError):
        _gov(statement="")


def test_confidential_plus_external_llm_needs_a_real_statement():
    """값만 True 로 두고 문장이 침묵하면 **실수로 켜진 것과 구분되지 않는다.**"""
    with pytest.raises(ValidationError, match="statement 에 그 결정을 적는다"):
        _gov(sensitivity=Sensitivity.CONFIDENTIAL, external_llm_allowed=True, statement="허용")


def test_confidential_with_a_written_decision_is_allowed():
    """적어두면 통과한다 — 막는 게 아니라 **기록을 강제**하는 것이다."""
    g = _gov(sensitivity=Sensitivity.CONFIDENTIAL, external_llm_allowed=True,
             statement="실험 목적이라 근거 본문의 외부 전송을 허용한다 — 2026-09-18 사용자 결정")
    assert g.external_llm_allowed is True


def test_confidential_without_external_llm_needs_no_long_statement():
    """외부로 안 내보내면 긴 문장을 강요하지 않는다 — 규칙이 걸리는 자리는 한 곳뿐이다."""
    assert _gov(sensitivity=Sensitivity.CONFIDENTIAL, external_llm_allowed=False,
                statement="고객사").sensitivity is Sensitivity.CONFIDENTIAL


# ── ③ 빈 스냅샷·잘못된 해시는 만들어지지 않는다 ─────────────────────────
def test_empty_snapshot_is_rejected():
    with pytest.raises(ValidationError):
        _snap([])


def test_malformed_hash_is_rejected():
    with pytest.raises(ValidationError):
        SourceFile(source_id="a", path="docs/a", content_hash="deadbeef", bytes=1)


def test_roundtrip_survives_json():
    """디스크를 거쳐도 계약이 유지된다 — 런 결과에 실리려면 직렬화가 돌아야 한다."""
    s = _snap(_files(("a", b"alpha"), ("b", b"beta")))
    again = SourceSnapshot(**__import__("json").loads(s.model_dump_json()))
    assert again.source_snapshot_id == s.source_snapshot_id


# ── ④ RUNBOOK §0 게이트 — **런 결과에 스냅샷 id 가 실린다** ─────────────
def test_run_result_carries_the_snapshot_id():
    """🔴 골든셋 판과 **같은 이유**다 — 골든셋이 같아도 코퍼스가 바뀌면 비교가 무효다.

    `runs/*.jsonl` 에 이 값이 없으면 *"어느 run 끼리 비교 가능한가"* 를 답할 수 없다.
    """
    from rag.evaluation.retrieval import RunResult
    files = _files(("a", b"alpha"))
    sid = derive_snapshot_id(files)
    r = RunResult(source_snapshot_id=sid, corpus_version="v1-sample")
    assert r.source_snapshot_id == sid
    # 디스크를 거쳐도 남는다 — 사이드카로 나가는 값이다
    import json as _json
    assert _json.loads(r.model_dump_json())["source_snapshot_id"] == sid


def test_run_result_without_snapshot_is_still_constructible_but_says_so():
    """▲ 없어도 만들어진다 — **`None` 이 "안 실렸다" 는 사실을 말한다.**

    막지 않는 이유: 스냅샷 층이 없는 코퍼스도 돌아야 하고, 그 사실은
    `None` 으로 드러나는 편이 낫다. 게이트는 `parts` 가 본다.
    """
    from rag.evaluation.retrieval import RunResult
    assert RunResult().source_snapshot_id is None


# ── ⑤ 대조 로직 — **`embed_run` 이 부르는 그 함수다** ────────────────────
def _write(dirpath, **files):
    dirpath.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (dirpath / name).write_bytes(body)


def _make(tmp_path, **files):
    """docs/ 를 만들고 그 위에 스냅샷을 찍어 (docs_dir, snapshot_path) 를 준다."""
    import json as _json
    docs = tmp_path / "corpus" / "docs"
    _write(docs, **files)
    from rag.snapshot import scan_dir
    scanned = scan_dir(docs)
    snap = SourceSnapshot(
        source_snapshot_id=derive_snapshot_id(scanned), corpus_version="v1",
        acquisition_timestamp=datetime(2026, 9, 18, tzinfo=timezone.utc),
        files=scanned, governance=_gov())
    sp = tmp_path / "corpus" / "snapshot.json"
    sp.write_text(snap.model_dump_json(), encoding="utf-8")
    return docs, sp


def test_verify_passes_when_nothing_changed(tmp_path):
    from rag.snapshot import verify
    docs, sp = _make(tmp_path, **{"a.txt": b"alpha", "b.txt": b"beta"})
    assert verify(docs, sp).ok is True


def test_verify_catches_changed_content(tmp_path):
    """🔴 **같은 이름, 다른 내용** — 파일명만 보면 안 걸리는 종류다."""
    from rag.snapshot import verify
    docs, sp = _make(tmp_path, **{"a.txt": b"alpha"})
    (docs / "a.txt").write_bytes(b"ALPHA")
    r = verify(docs, sp)
    assert r.ok is False and r.changed == ["a"] and "내용이 바뀜" in r.reason()


def test_verify_catches_added_and_missing(tmp_path):
    from rag.snapshot import verify
    docs, sp = _make(tmp_path, **{"a.txt": b"alpha", "b.txt": b"beta"})
    (docs / "b.txt").unlink()
    (docs / "c.txt").write_bytes(b"gamma")
    r = verify(docs, sp)
    assert r.ok is False and r.missing == ["b"] and r.added == ["c"]


def test_verify_ignores_hidden_files(tmp_path):
    """▲ `.DS_Store` 가 코퍼스 동일성을 흔들면 **검사가 매번 거짓 경보**를 낸다."""
    from rag.snapshot import verify
    docs, sp = _make(tmp_path, **{"a.txt": b"alpha"})
    (docs / ".DS_Store").write_bytes(b"junk")
    assert verify(docs, sp).ok is True
