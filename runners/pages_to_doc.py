"""파싱본 여러 개 → **한 문서의 여러 쪽**으로 묶는다. 의존성 `pydantic` 뿐.

**왜 필요한가.** 한 문서가 **파일 여러 개로 쪼개져 오는 코퍼스**가 있다 — 슬라이드를
장당 이미지로 내보낸 것이 그렇다. 파서는 파일 하나씩 읽으므로 파싱본도 파일 수만큼
생기고, 그러면 `index_dir(run, doc_id)` 규약상 **색인이 장마다 하나**가 되어
한 곳에서 검색할 수가 없다 (`runners/query.py` 는 색인 하나를 읽는다).

🔴 **이것은 `fusion` 이 아니다.** fusion 은 *같은 문서를 여러 파서로 읽은 출력*을 합치는
일이고(README 남은 결합), 이쪽은 *같은 파서로 읽은 여러 조각을 한 문서로 세우는* 일이다.
섞으면 "파서가 그렇게 줬다" 와 "우리가 그렇게 묶었다" 가 구분되지 않는다.

🔴 **쪽 번호를 파일명에서 추측하지 않는다.** `_s06` 이 6쪽이라는 것은 **코퍼스의 규약**이지
kit 이 알 일이 아니다 (`runners/parse.py` 의 *"이름에서 축을 추측하지 않는다"* 와 같은 규율).
그래서 `--page-from <정규식>` 으로 **코퍼스가 선언**하게 하고, 안 주면 **거부한다** —
순서대로 1,2,3 을 매기면 원래 쪽 번호가 조용히 사라진다.

    ./run.sh pages-to-doc <문서id> <파싱본...> --page-from '_s(\\d+)'
    ./run.sh pages-to-doc <문서id> <파싱본...> --page-from '_s(\\d+)' --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.schema.document import (OutlineEntry, ParsedArtifact,    # noqa: E402
                                 ParserStatus, RawPage)

SUFFIX = ".parsed.json"


def _die(msg: str) -> None:
    # 🔴 조용히 넘어가지 않는다 — 여기서 뭉개면 색인까지 가서야 이상해진다
    print(f"  ✗ {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="파싱본 여러 개를 한 문서의 여러 쪽으로 묶는다")
    ap.add_argument("document_id", help="합친 문서의 id. 색인 이름이 여기서 나온다")
    ap.add_argument("parsed", nargs="+", help="묶을 파싱본 경로")
    ap.add_argument("--page-from", required=True, metavar="REGEX",
                    help="파싱본 이름에서 쪽 번호를 뽑는 정규식. 그룹 1 이 번호다. "
                         r"예: '_s(\d+)'  ← **코퍼스가 정한다**")
    ap.add_argument("--out", default="corpus/parsed", help="둘 곳")
    ap.add_argument("--dry-run", action="store_true",
                    help="쓰지 않고 무엇이 어떻게 묶이는지만 보여준다")
    a = ap.parse_args()

    try:
        pat = re.compile(a.page_from)
    except re.error as e:
        _die(f"--page-from 정규식이 잘못됐다: {e}")
    if pat.groups < 1:
        _die("--page-from 에 캡처 그룹이 없다 — 쪽 번호를 어디서 읽을지 정해야 한다")

    arts: list[tuple[int, Path, ParsedArtifact]] = []
    for raw in a.parsed:
        p = Path(raw)
        if not p.is_file():
            _die(f"없다: {p}")
        m = pat.search(p.name)
        if not m:
            # **못 뽑으면 거부한다.** 1 을 넣어 눙치면 그 문서만 쪽이 없어진다
            _die(f"{p.name}: --page-from 이 안 맞는다 — 쪽 번호를 못 읽었다")
        try:
            page_no = int(m.group(1))
        except ValueError:
            _die(f"{p.name}: 뽑은 값이 숫자가 아니다 — {m.group(1)!r}")
        if page_no < 1:
            _die(f"{p.name}: 쪽 번호가 {page_no} 다 — RawPage.page_no 는 1 이상이어야 한다")
        art = ParsedArtifact(**json.loads(p.read_text(encoding="utf-8")))
        arts.append((page_no, p, art))

    arts.sort(key=lambda t: t[0])

    # ── 묶어도 되는지 먼저 본다 ───────────────────────────────────────────
    ids = {art.parser_id for _, _, art in arts}
    vers = {art.parser_version for _, _, art in arts}
    if len(ids) > 1 or len(vers) > 1:
        # 🔴 파서가 섞이면 "파서 하나의 산출물" 이라는 ParsedArtifact 의 정의가 깨진다
        _die(f"파서가 섞였다 — id={sorted(ids)} version={sorted(vers)}. "
             f"같은 파서로 읽은 것만 묶는다")
    bad = [str(p.name) for _, p, art in arts if art.status is not ParserStatus.OK]
    if bad:
        _die(f"status 가 ok 가 아닌 것이 있다: {', '.join(bad)} — 먼저 다시 파싱한다")
    pages_seen: dict[int, str] = {}
    for page_no, p, _ in arts:
        if page_no in pages_seen:
            _die(f"쪽 {page_no} 가 둘이다: {pages_seen[page_no]} · {p.name}")
        pages_seen[page_no] = p.name

    # ── 묶는다 ───────────────────────────────────────────────────────────
    parser_id = arts[0][2].parser_id
    parser_version = arts[0][2].parser_version
    raw_pages: list[RawPage] = []
    outline: list[OutlineEntry] = []
    sources: list[str] = []

    for page_no, p, art in arts:
        if len(art.raw_pages) != 1:
            # ▲ 조각 하나가 여러 쪽이면 쪽 번호 규칙이 성립하지 않는다.
            #   이 도구는 **1파일=1쪽** 코퍼스만 맡는다 — 아니면 거부한다
            _die(f"{p.name}: raw_pages 가 {len(art.raw_pages)} 개다 — "
                 f"이 도구는 조각 하나가 쪽 하나인 코퍼스만 묶는다")
        src = art.raw_pages[0]
        raw_pages.append(RawPage(page_no=page_no, text=src.text, blocks=src.blocks))
        # outline 의 쪽도 옮긴다 — 원래 값은 조각 안에서의 1 이라 그대로 두면 전부 1쪽이 된다
        for e in art.outline:
            outline.append(OutlineEntry(level=e.level, title=e.title, page_no=page_no))
        sources.append(p.name)

    merged = ParsedArtifact(
        parsed_id=f"{a.document_id}::{parser_id}::v1",
        document_id=a.document_id,
        parser_id=parser_id, parser_version=parser_version,
        # 🔴 **묶었다는 사실과 재료를 남긴다.** 안 남기면 이 파싱본이 어디서 왔는지
        #    되짚을 수 없고, "파서가 그렇게 줬다" 로 읽히게 된다
        parser_config={**arts[0][2].parser_config,
                       "merged_by": "pages_to_doc",
                       "merged_page_from": a.page_from,
                       "merged_sources": ",".join(sources)},
        status=ParserStatus.OK,
        raw_pages=raw_pages, outline=outline,
    )

    blocks = sum(len(p.blocks or []) for p in merged.raw_pages)
    print(f"■ {a.document_id} ← 조각 {len(arts)}개 · 쪽 {sorted(pages_seen)} · "
          f"block {blocks} · outline {len(outline)}")
    per_page = {rp.page_no: len(rp.blocks or []) for rp in raw_pages}
    for page_no, p, _ in arts:
        print(f"    p{page_no:<3} ← {p.name:34} block {per_page[page_no]}")

    if a.dry_run:
        print("  ▲ dry-run — 쓰지 않았다")
        return 0

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{a.document_id}{SUFFIX}"
    dst.write_text(merged.model_dump_json(indent=2), encoding="utf-8")
    print(f"  → {dst}  ({dst.stat().st_size // 1024}KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
