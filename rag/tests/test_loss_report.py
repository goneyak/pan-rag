"""손실 리포트의 **기준(분모)** 계약 — `runners/loss.py`.

🔴 **왜 이 파일이 생겼나** `[실측 2026-09-18]` — `loss` 가 합친 문서의 원본 기준을
**조각 하나의 값**으로 읽어 `element 12`(실제 90) · `쪽 500%` 를 찍고 있었다.
`pages_to_doc` 가 `parser_config` 를 첫 조각에서 물려받기 때문이다.
**데이터는 정상이었고 리포트만 틀렸다.** 에러는 안 났다 — 그럴듯한 숫자가 나왔을 뿐이다.

▲ **이 파일이 재는 것** — 기준을 어디서 가져오나(물려받은 값 / 부품 합계 / 안 쟀다) 뿐이다.
**보존율이 맞나는 안 잰다** — 그건 각 층 구현의 몫이다.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runners"))

import loss  # noqa: E402
from rag.schema.document import ParsedArtifact, ParserStatus  # noqa: E402


def part(tmp: Path, doc_id: str, *, elements: int, pages: int) -> Path:
    """부품 파싱본 하나. `dbx_json` 어댑터가 남기는 두 키만 흉내낸다 —
    🔴 키 이름이 바뀌면 여기가 먼저 깨져야 한다(그게 이 픽스처의 일이다)."""
    art = ParsedArtifact(
        parsed_id=f"{doc_id}::t::v1", document_id=doc_id,
        parser_id="t", parser_version="1", status=ParserStatus.OK,
        parser_config={"source": f"{doc_id}.raw", "declared_pages": pages,
                       "source_elements": elements},
        raw_pages=[{"page_no": 1, "text": "본문", "blocks": []}])
    p = tmp / f"{doc_id}.parsed.json"
    p.write_text(art.model_dump_json(indent=1), encoding="utf-8")
    return p


def merged(tmp: Path, parts: list[Path], *, doc_id: str = "merged") -> Path:
    """`pages_to_doc` 가 내는 형태 — **첫 조각의 `parser_config` 를 물려받는다.**
    바로 이 물려받음이 결함의 뿌리라, 픽스처도 그대로 물려받게 만든다."""
    first = json.loads(parts[0].read_text(encoding="utf-8"))
    art = ParsedArtifact(
        parsed_id=f"{doc_id}::t::v1", document_id=doc_id,
        parser_id="t", parser_version="1", status=ParserStatus.OK,
        parser_config={**first["parser_config"], "merged_by": "pages_to_doc",
                       "merged_sources": ",".join(p.name for p in parts)},
        raw_pages=[{"page_no": i, "text": "본문", "blocks": []}
                   for i in range(1, len(parts) + 1)])
    p = tmp / f"{doc_id}.parsed.json"
    p.write_text(art.model_dump_json(indent=1), encoding="utf-8")
    return p


def load(p: Path) -> ParsedArtifact:
    return ParsedArtifact.model_validate_json(p.read_text(encoding="utf-8"))


def test_plain_document_uses_what_the_parser_left(tmp_path):
    """합치지 않은 문서는 파서가 남긴 값이 그대로 기준이다."""
    p = part(tmp_path, "solo", elements=12, pages=1)
    assert loss.source_baseline(load(p), p) == (12, 1, "파서가 남긴 값")


def test_merged_document_sums_its_parts(tmp_path):
    """🔴 **합친 문서는 물려받은 값을 쓰지 않는다** — 부품을 합쳐서 센다.
    앞 판은 첫 조각의 12 를 문서 전체 기준으로 썼고, 그래서 쪽 보존율이 500% 였다."""
    parts = [part(tmp_path, f"d_s{i}", elements=n, pages=1)
             for i, n in enumerate([12, 27, 22], start=1)]
    els, pages, why = loss.source_baseline(load(merged(tmp_path, parts)),
                                           tmp_path / "merged.parsed.json")
    assert (els, pages) == (61, 3)          # 12+27+22 · 조각 하나의 12 가 아니다
    assert "부품" in why                     # 어디서 온 수인지 화면에 적힌다


def test_missing_part_is_not_measured_not_zero(tmp_path):
    """🔴 **분모를 못 구하면 `None` 이다. 0 도, 물려받은 값도 아니다.**
    `section_match_audit` 의 `NOT_MEASURED` 와 같은 규율 — *안 쟀다* 와 *0* 은 다른 말이다."""
    parts = [part(tmp_path, f"d_s{i}", elements=5, pages=1) for i in (1, 2)]
    m = merged(tmp_path, parts)
    parts[1].unlink()                        # 배포본엔 부품이 없을 수 있다
    els, pages, why = loss.source_baseline(load(m), m)
    assert (els, pages) == (None, None)
    assert "안 쟀다" in why


def test_report_says_what_it_counted(tmp_path):
    """🔴 **화면이 무엇을 센 chunk 인지 말해야 한다** — `loss` 의 chunk 는
    `block` 청커의 element 1:1 이고 **파이프라인 청크 수가 아니다**(같은 문서에서 90 vs 29).
    안 적으면 다음 사람이 이 수를 실제 청크 수로 읽는다."""
    src = REPO / "corpus.toy"
    md = next(iter(sorted(src.rglob("*.md"))), None)
    if md is None:
        import pytest
        pytest.skip("corpus.toy 에 마크다운이 없다")
    out = tmp_path / "parsed"
    subprocess.run([sys.executable, str(REPO / "runners" / "parse.py"), str(md),
                    "--out", str(out)], check=True, cwd=REPO, capture_output=True)
    parsed = next(iter(sorted(out.glob("*.parsed.json"))))
    r = subprocess.run([sys.executable, str(REPO / "runners" / "loss.py"), str(parsed)],
                       check=True, cwd=REPO, capture_output=True, text=True)
    assert "block 청커 · element 1:1" in r.stdout
    assert "파이프라인 청크 수가 아니다" in r.stdout
