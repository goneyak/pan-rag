"""이미지 프로파일러 계약 — **싸고 결정적으로, 추정 없이** (RUNBOOK §1-b).

재는 것 셋.
  ① 헤더에서 **해상도**를 읽는다 — 이미지 코퍼스에서 OCR/VLM 품질이 여기 걸린다
  ② **못 쟀으면 `None`·표시를 남긴다** — 0 으로 채우면 "작은 이미지" 로 읽힌다
  ③ `has_text_layer` · `has_native_outline` 이 **False** 다 — 추정이 아니라 포맷의 성질이고,
     이 두 줄이 §2(OCR 계열)·§3(구조 어댑터 무용)의 선택을 가른다
"""
from __future__ import annotations

import struct
import zlib

from rag.profilers.image import ImageProfiler, _jpeg_size, _png_size


def _png(w: int, h: int) -> bytes:
    """유효한 최소 PNG — IHDR 까지만 있으면 크기를 읽을 수 있다."""
    ihdr = struct.pack(">II", w, h) + bytes([8, 2, 0, 0, 0])
    chunk = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
    chunk += struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk


def _jpeg(w: int, h: int) -> bytes:
    """SOI + APP0(건너뛰어야 한다) + SOF0. **마커를 따라가는지** 확인하는 모양이다."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">H", 17) + bytes([8]) + struct.pack(">HH", h, w) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


# ── ① 해상도를 읽는다 ────────────────────────────────────────────────────
def test_png_size_from_header():
    assert _png_size(_png(1920, 1080)) == (1920, 1080)


def test_jpeg_size_skips_app0_and_finds_sof():
    """🔴 SOF 앞에 다른 세그먼트가 있다 — 고정 오프셋으로 읽으면 틀린다."""
    assert _jpeg_size(_jpeg(960, 540)) == (960, 540)


def test_profile_reports_resolution(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(_png(960, 540))
    prof = ImageProfiler().profile(p, "a")
    assert prof.metadata["width"] == 960 and prof.metadata["height"] == 540
    assert prof.metadata["pixels"] == 960 * 540


# ── ② 못 쟀으면 그렇게 말한다 ────────────────────────────────────────────
def test_unreadable_header_is_marked_unmeasured_not_zero(tmp_path):
    """🔴 **0 으로 채우면 "작은 이미지" 로 읽힌다.** 못 잰 것과 작은 것은 다르다."""
    p = tmp_path / "broken.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4)      # IHDR 가 없다
    prof = ImageProfiler().profile(p, "broken")
    assert "width" not in prof.metadata
    assert prof.metadata["size_read"] == "unmeasured" and prof.metadata["why"]


def test_garbage_jpeg_does_not_raise(tmp_path):
    """깨진 파일에도 **터지지 않는다** — 프로파일은 파싱 전에 도는 싼 단계다."""
    p = tmp_path / "x.jpg"
    p.write_bytes(b"\xff\xd8" + b"\x00" * 50)
    assert ImageProfiler().profile(p, "x").fmt == "jpeg"


# ── ③ 포맷의 성질은 추정이 아니다 ────────────────────────────────────────
def test_image_has_no_text_layer_and_no_outline(tmp_path):
    """🔴 이 두 줄이 §2(OCR 계열이 필요하다)·§3(`pdf_outline` 무용)을 **예고한다.**"""
    p = tmp_path / "a.png"
    p.write_bytes(_png(100, 100))
    prof = ImageProfiler().profile(p, "a")
    assert prof.has_text_layer is False
    assert prof.has_native_outline is False
    assert prof.empty_text_units == 1 and prof.unit_count == 1
    assert prof.unit == "image"          # 쪽·슬라이드인지는 **파일이 모른다**


def test_profiler_claims_only_image_suffixes(tmp_path):
    pr = ImageProfiler()
    assert pr.can_profile(tmp_path / "a.JPG") and pr.can_profile(tmp_path / "a.png")
    assert not pr.can_profile(tmp_path / "a.pdf") and not pr.can_profile(tmp_path / "a.md")


def test_producer_is_none_not_guessed(tmp_path):
    """EXIF 를 안 읽는다 — **못 재는 값은 `None`.** 빈 문자열로 채우지 않는다."""
    p = tmp_path / "a.png"
    p.write_bytes(_png(10, 10))
    assert ImageProfiler().profile(p, "a").producer is None


# ── ④ Corpus Profile — **분모 없는 비율을 만들 수 없다** (RUNBOOK §1-a) ──
def test_modality_requires_a_basis():
    """🔴 *"분모가 다른 두 비율을 비교하면 배수가 틀린다"* — 그래서 `basis` 가 필수다."""
    import pytest
    from pydantic import ValidationError
    from rag.schema.profile import ModalityRatio
    with pytest.raises(ValidationError):
        ModalityRatio(total=10, counts={"prose": 5})       # basis 없음


def test_modality_counts_cannot_exceed_total():
    import pytest
    from pydantic import ValidationError
    from rag.schema.profile import ModalityRatio
    with pytest.raises(ValidationError, match="분모를 잘못 잡았다"):
        ModalityRatio(basis="element", total=3, counts={"prose": 5})


def test_modality_ratio_is_derived_not_stored():
    """비율을 저장하지 않는다 — **counts 와 total 이 정본**이라 검산이 된다."""
    from rag.schema.profile import ModalityRatio
    m = ModalityRatio(basis="element", total=90, counts={"prose": 56, "table": 19})
    assert round(m.ratio["table"], 4) == round(19 / 90, 4)


def test_corpus_profile_without_snapshot_says_so():
    """▲ 층 0 을 안 세운 코퍼스도 프로파일은 만들어진다 — **`None` 이 그 사실을 말한다.**"""
    from rag.schema.profile import CorpusProfile
    cp = CorpusProfile(document_count=1, facet_note="축 없음")
    assert cp.source_snapshot_id is None and cp.modality is None


def test_facet_with_one_value_is_still_recorded():
    """🔴 값이 1개여도 **숨기지 않는다** — 축 필터가 왜 이득이 없는지 다음 사람이 알아야 한다."""
    from rag.schema.profile import CorpusProfile, FacetSpec
    cp = CorpusProfile(document_count=5, facet=FacetSpec(name="edition", ordered=True, values=1),
                       facet_note="판본 축은 있으나 이 샘플은 한 판본뿐이라 지금은 무의미하다")
    assert cp.facet.values == 1 and "무의미" in cp.facet_note


# ── ⑤ 헤더에서 **지나가는 값을 줍는다** — "어디서 왔나" 를 가른다 ────────
def _png_with(w, h, *, phys_ppm=None, software=None, color_type=2):
    """pHYs·tEXt 를 붙인 PNG. 청크를 **따라가는지** 확인하는 모양이다."""
    def chunk(typ, body):
        return (struct.pack(">I", len(body)) + typ + body
                + struct.pack(">I", zlib.crc32(typ + body) & 0xFFFFFFFF))
    ihdr = struct.pack(">II", w, h) + bytes([8, color_type, 0, 0, 0])
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    if phys_ppm:
        out += chunk(b"pHYs", struct.pack(">IIB", phys_ppm, phys_ppm, 1))
    if software:
        out += chunk(b"tEXt", b"Software\x00" + software.encode())
    return out + chunk(b"IDAT", b"\x00")


def test_png_dpi_from_phys(tmp_path):
    """🔴 **DPI 가 '어디서 왔나' 를 가른다** — 96 은 화면, 200~600 은 인쇄물 스캔."""
    p = tmp_path / "a.png"
    p.write_bytes(_png_with(960, 540, phys_ppm=3780))      # 3780 ppm ≈ 96 DPI
    assert ImageProfiler().profile(p, "a").metadata["dpi"] == 96


def test_png_software_becomes_producer(tmp_path):
    """§1-b 가 요구하는 **생성기**다 — 변환 경로가 결함을 예고한다."""
    p = tmp_path / "a.png"
    p.write_bytes(_png_with(10, 10, software="SomeExporter 1.2"))
    prof = ImageProfiler().profile(p, "a")
    assert prof.producer == "SomeExporter 1.2"
    assert "producer" not in prof.metadata                 # 1급 필드로 옮겨졌다


def test_png_grayscale_is_reported(tmp_path):
    """채널 1 = 흑백. **스캔본 정황**이지 단정이 아니다 — 판단은 읽는 쪽이 한다."""
    p = tmp_path / "a.png"
    p.write_bytes(_png_with(10, 10, color_type=0))
    m = ImageProfiler().profile(p, "a").metadata
    assert m["channels"] == 1 and m["color_type"] == "gray"


def test_jpeg_header_fields(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(_jpeg(960, 540))
    m = ImageProfiler().profile(p, "a").metadata
    assert m["channels"] == 3 and m["bit_depth"] == 8
    assert m["jpeg_mode"] == "baseline"


def test_missing_exif_is_recorded_not_silent(tmp_path):
    """🔴 *"안 읽었다"* 와 *"없다"* 를 가른다 — 앞 판은 그 구분이 아예 없었다."""
    p = tmp_path / "a.jpg"
    p.write_bytes(_jpeg(10, 10))
    assert ImageProfiler().profile(p, "a").metadata["has_exif"] is False


def test_unknown_format_says_it_has_no_header_parser(tmp_path):
    """tiff·webp 는 헤더 파서가 없다. **없다고 적는다** — 0 으로 채우지 않는다."""
    p = tmp_path / "a.tiff"
    p.write_bytes(b"II*\x00" + b"\x00" * 40)
    m = ImageProfiler().profile(p, "a").metadata
    assert m["header_parser"] == "none" and m["size_read"] == "unmeasured"
