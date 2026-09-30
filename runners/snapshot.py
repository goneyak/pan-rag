"""층 0 — 코퍼스 스냅샷을 **만들고 · 대조한다** (RUNBOOK §0). 의존성 `pydantic` 뿐.

    ./run.sh snapshot create --corpus-version <판> --sensitivity <public|internal|confidential> \\
        --statement "<민감도를 사람 말로>" --decided-by <누구> [--external-llm]
    ./run.sh snapshot verify          # 지금 파일이 스냅샷과 같은가
    ./run.sh snapshot show            # 무엇이 못박혀 있나

🔴 **`create` 는 기존 스냅샷을 덮어쓰지 않는다.** 코퍼스가 바뀌었으면 `--corpus-version` 을
올려서 **새 판**으로 만든다. 같은 판 이름에 다른 내용을 담으면 **런 비교가 조용히 무효**가 된다.

🔴 **`verify` 가 이 층의 본체다.** 만드는 것은 한 번이고 대조는 매번이다.
파일이 갱신본으로 교체되거나 판 하나가 추가되면 **에러가 아니라 다른 해시**로 나타난다.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.schema.snapshot import (Governance, Sensitivity,         # noqa: E402
                                 SourceSnapshot, derive_snapshot_id)
# 🔴 **훑기·대조는 `rag/snapshot.py` 가 갖는다** — `embed_run` 도 **같은 것**을 부른다.
# 러너가 자기 사본을 들면 두 검사가 곧 어긋나고, 어긋난 검사는 없느니만 못하다
from rag.snapshot import load_snapshot, scan_dir, verify          # noqa: E402

DEFAULT_DOCS = "corpus/docs"
DEFAULT_OUT = "corpus/snapshot.json"


def _load(path: Path) -> SourceSnapshot:
    if not path.is_file():
        raise SystemExit(f"  ✗ 스냅샷이 없다: {path} — `./run.sh snapshot create` 를 먼저 돌린다")
    return load_snapshot(path)


def cmd_create(a: argparse.Namespace) -> int:
    docs = Path(a.docs)
    if not docs.is_dir():
        raise SystemExit(f"  ✗ 문서 폴더가 없다: {docs}")
    files = scan_dir(docs)
    if not files:
        raise SystemExit(f"  ✗ {docs} 에 파일이 없다")

    out = Path(a.out)
    if out.is_file() and not a.force:
        old = _load(out)
        if old.corpus_version == a.corpus_version:
            # 🔴 같은 판 이름에 다른 내용을 담으면 런 비교가 조용히 무효가 된다
            raise SystemExit(
                f"  ✗ 이미 판 '{a.corpus_version}' 스냅샷이 있다 ({out}).\n"
                f"    코퍼스가 바뀌었으면 --corpus-version 을 올린다. "
                f"정말 덮어쓰려면 --force")

    snap = SourceSnapshot(
        source_snapshot_id=derive_snapshot_id(files),
        corpus_version=a.corpus_version,
        acquisition_timestamp=datetime.now(timezone.utc),
        files=files,
        governance=Governance(
            sensitivity=Sensitivity(a.sensitivity),
            external_llm_allowed=a.external_llm,
            statement=a.statement,
            decided_by=a.decided_by,
            decided_at=date.today(),
            retention=a.retention, audience=a.audience),
    )
    if a.dry_run:
        _show(snap, files_detail=True)
        print("  ▲ dry-run — 쓰지 않았다")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(snap.model_dump_json(indent=2), encoding="utf-8")
    _show(snap, files_detail=True)
    print(f"  → {out}")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    snap = _load(Path(a.out))
    r = verify(Path(a.docs), Path(a.out))       # 🔴 판정은 `rag/snapshot.py` 가 한다

    print(f"■ 스냅샷 대조 — 판 '{snap.corpus_version}'")
    print(f"  선언 {r.declared_count}개 · 현재 {r.live_count}개")
    if r.ok:
        print(f"  ✅ snapshot_id 일치\n     {r.declared_id}")
        return 0
    for label, items in (("없어짐", r.missing), ("새로 생김", r.added), ("내용이 바뀜", r.changed)):
        if items:
            print(f"  🔴 {label} {len(items)}: {', '.join(items)}")
    if not (r.missing or r.added or r.changed):
        # 목록·해시는 맞는데 id 가 다르다 = **파생 규칙이 바뀌었다.** 그것도 비교 불가다
        print(f"  🔴 snapshot_id 불일치 — 선언 {r.declared_id} · 현재 {r.live_id}")
    print("  ⇒ **코퍼스가 바뀌었다.** 이 스냅샷 아래 잰 값은 지금 파일의 것이 아니다")
    return 1


def _show(snap: SourceSnapshot, files_detail: bool = False) -> None:
    g = snap.governance
    print(f"■ Source Snapshot — 판 '{snap.corpus_version}'")
    print(f"  id        {snap.source_snapshot_id}")
    print(f"  받은 시각  {snap.acquisition_timestamp.isoformat()}")
    print(f"  파일      {len(snap.files)}개 · {sum(f.bytes for f in snap.files):,} bytes")
    print(f"  민감도     {g.sensitivity.value} · 외부 LLM "
          f"{'**허용**' if g.external_llm_allowed else '금지'}")
    print(f"  선언      {g.statement}")
    print(f"  정한 사람  {g.decided_by} · {g.decided_at.isoformat()}")
    if g.retention:
        print(f"  보존      {g.retention}")
    if g.audience:
        print(f"  열람      {g.audience}")
    if files_detail:
        for f in snap.files:
            print(f"    {f.source_id:22} {f.bytes:>9,}  {f.content_hash[:23]}…")


def cmd_show(a: argparse.Namespace) -> int:
    _show(_load(Path(a.out)), files_detail=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="층 0 — 코퍼스 스냅샷 (RUNBOOK §0)")
    ap.add_argument("--docs", default=DEFAULT_DOCS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="스냅샷을 만든다")
    c.add_argument("--corpus-version", required=True, help="사람이 읽는 판 라벨. 정체는 해시다")
    c.add_argument("--sensitivity", required=True,
                   choices=[s.value for s in Sensitivity])
    c.add_argument("--statement", required=True,
                   help="🔴 민감도를 **사람 말로**. 값만 있으면 다음 사람이 왜 그런지 모른다")
    c.add_argument("--decided-by", required=True)
    c.add_argument("--external-llm", action="store_true",
                   help="근거 본문이 외부 LLM 으로 나가도 되나 (§9·§11 이 읽는다)")
    c.add_argument("--retention", default=None)
    c.add_argument("--audience", default=None)
    c.add_argument("--force", action="store_true", help="같은 판을 덮어쓴다 — 보통 쓰지 않는다")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(fn=cmd_create)

    v = sub.add_parser("verify", help="지금 파일이 스냅샷과 같은가")
    v.set_defaults(fn=cmd_verify)

    s = sub.add_parser("show", help="무엇이 못박혀 있나")
    s.set_defaults(fn=cmd_show)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
