"""이미지 프로파일러 — 포맷 · **해상도** · text layer 부재. **의존성 0.**

🔴 **왜 의존성 0 인가** — `Pillow` 를 쓰면 EXIF 까지 얻지만, `registry` 주석이
*"무거운 파서는 여기 넣지 않는다"* 고 정해뒀고 §1 이 요구하는 것은 **싸고 결정적인 것**뿐이다.
헤더에서 크기를 읽는 데는 표준 라이브러리로 충분하다. 못 재는 값은 **`None` 으로 둔다.**

🔴 **해상도가 이 포맷의 핵심 관측이다.** 이미지 코퍼스는 파싱이 OCR/VLM 으로 가는데,
**그 품질이 해상도에 크게 걸린다** — 다른 프로젝트 실측: 960×540 에서 제목·섹션명 보존 38%,
1920×1080 에서 69%(같은 모델·같은 문서). 그래서 `metadata` 에 **숫자로** 남긴다.
▲ **"해상도가 낮다" 고 쓰지 않는다** — 임계는 모델과 문서가 정하고, 판단은 읽는 쪽이 한다.

▲ **`has_text_layer=False` 는 추정이 아니라 사실이다** — 이미지 파일 포맷에는 텍스트 층이
없다. `has_native_outline=False` 도 같다. 🔴 **이 두 줄이 §2·§3 의 선택을 가른다**:
파싱은 OCR/VLM 계열로 가야 하고, 구조 어댑터는 `pdf_outline` 류가 무용이다.
"""
from __future__ import annotations

import struct
from pathlib import Path

from rag import registry
from rag.profilers.base import ProfilerBase
from rag.schema.profile import DocumentProfile

SUFFIXES = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png",
            ".tif": "tiff", ".tiff": "tiff", ".webp": "webp", ".bmp": "bmp"}

# JPEG 에서 크기를 들고 있는 SOF 마커. DHT(C4)·JPG(C8)·DAC(CC) 는 SOF 가 아니다
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


# PNG color type → 채널 수. 팔레트(3)는 색인이라 **저장 채널은 1**이지만 표현은 RGB 다
_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_PNG_COLOR = {0: "gray", 2: "rgb", 3: "palette", 4: "gray+alpha", 6: "rgba"}


def _png_meta(data: bytes) -> dict[str, object]:
    """PNG — IHDR 는 고정 오프셋, DPI(`pHYs`)·생성기(`tEXt`)는 청크를 훑는다.

    ▲ **JPEG 와 같은 항목을 담는다** — 포맷마다 재는 게 다르면 코퍼스를 가로질러 비교할 수 없다.
    """
    out: dict[str, object] = {"has_exif": False}
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return out
    w, h = struct.unpack(">II", data[16:24])
    out["width"], out["height"], out["pixels"] = w, h, w * h
    out["bit_depth"] = data[24]
    ct = data[25]
    out["channels"] = _PNG_CHANNELS.get(ct, 0)
    out["color_type"] = _PNG_COLOR.get(ct, str(ct))
    out["png_interlace"] = bool(data[28])

    i = 8                                  # 청크를 따라간다: len(4) + type(4) + data + crc(4)
    n = len(data)
    while i + 8 <= n:
        ln = struct.unpack(">I", data[i:i + 4])[0]
        typ = data[i + 4:i + 8]
        body = data[i + 8:i + 8 + ln]
        if typ == b"pHYs" and len(body) >= 9:
            ppx, _ppy, unit = struct.unpack(">IIB", body[:9])
            if unit == 1 and ppx:          # 1 = 미터당 픽셀
                out["dpi"] = round(ppx * 0.0254)
            # unit==0 이면 **비율뿐이라 DPI 를 모른다** — 담지 않는다
        elif typ in (b"tEXt", b"iTXt") and b"Software" in body[:16]:
            # 생성기. §1-b 가 *"변환 경로가 결함을 예고한다"* 고 요구하는 값이다
            try:
                out["producer"] = body.split(b"\x00", 1)[1].decode("utf-8", "replace")[:80]
            except Exception:
                pass
        elif typ in (b"IDAT", b"IEND"):
            break                          # 픽셀 데이터부터는 볼 것이 없다
        i += 12 + ln
    return out


def _png_size(data: bytes) -> tuple[int, int] | None:
    """크기만 필요할 때. `_png_meta` 의 얇은 껍데기다 — 순회를 두 벌 두지 않는다."""
    m = _png_meta(data)
    w, h = m.get("width"), m.get("height")
    return (w, h) if w and h else None    # type: ignore[return-value]


def _jpeg_meta(data: bytes) -> dict[str, object]:
    """JPEG 마커를 한 번 훑어 **지나가는 값을 모두 줍는다.**

    🔴 **크기만 읽고 나머지를 버리던 것을 고쳤다** `[2026-09-18]`. 같은 순회에서
    이미 지나가는 값인데 안 담아서, *"이 이미지가 어디서 왔나"* 를 못 답했다.

    | 값 | 어디서 | 무엇을 가르나 |
    |---|---|---|
    | 크기 | SOF | 해상도 |
    | **DPI** | APP0/JFIF density | **96 = 화면 · 200~600 = 인쇄물 스캔** |
    | 채널·비트 | SOF | 채널 1 = 흑백(스캔 정황) · 3 = 컬러 |
    | 모드 | SOF0 vs SOF2 | baseline / progressive |
    | **EXIF 유무** | APP1 | 🔴 *"안 읽었다"* 와 *"없다"* 를 가른다 |

    ▲ **전체를 메모리에 올리지 않는다** — 호출부가 앞부분만 읽어 넘긴다.
      SOF 가 그 안에 없으면 크기가 빠진다(= **못 쟀다**, 0 이 아니다).
    """
    out: dict[str, object] = {"has_exif": False}
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return out
    i, n = 2, len(data)
    while i + 3 < n:
        if data[i] != 0xFF:
            i += 1                       # 마커가 아니면 한 칸 밀어 다시 찾는다
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2                       # 길이 없는 마커
            continue
        if i + 3 >= n:
            break
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        body = data[i + 4:i + 2 + seg_len]

        if marker == 0xE0 and len(body) >= 12 and body[:4] == b"JFIF":
            # density unit: 0=비율만(단위 없음) · 1=DPI · 2=DPCM
            unit = body[7]
            xd, yd = struct.unpack(">HH", body[8:12])
            if unit == 1 and xd:
                out["dpi"] = xd if xd == yd else f"{xd}x{yd}"
            elif unit == 2 and xd:       # cm → inch 로 옮겨 적는다(단위를 섞지 않는다)
                out["dpi"] = round(xd * 2.54)
            # unit==0 이면 **비율뿐이라 DPI 를 모른다** — 담지 않는다
        elif marker == 0xE1 and body[:6] == b"Exif\x00\x00":
            out["has_exif"] = True       # 있다는 사실만. 태그 해석은 이 층의 일이 아니다
        elif marker in _SOF:
            if len(body) >= 6:
                h, w = struct.unpack(">HH", body[1:5])
                out["width"], out["height"] = w, h
                out["pixels"] = w * h
                out["bit_depth"] = body[0]
                out["channels"] = body[5]
                out["jpeg_mode"] = "progressive" if marker in (0xC2, 0xC6, 0xCA) else "baseline"
            break                        # SOF 뒤는 압축 데이터다. 더 볼 것이 없다
        i += 2 + seg_len
    return out


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """크기만 필요할 때. `_jpeg_meta` 의 얇은 껍데기다 — 순회를 두 벌 두지 않는다."""
    m = _jpeg_meta(data)
    w, h = m.get("width"), m.get("height")
    return (w, h) if w and h else None    # type: ignore[return-value]


@registry.register("profiler", "image")
class ImageProfiler(ProfilerBase):
    profiler_id = "image"

    def can_profile(self, path: Path) -> bool:
        return path.suffix.lower() in SUFFIXES

    def profile(self, path: Path, document_id: str) -> DocumentProfile:
        fmt = SUFFIXES[path.suffix.lower()]
        size = path.stat().st_size
        # 헤더만 읽는다 — 파싱을 대신하지 않는다는 규율이 여기에도 걸린다.
        # 64KB 면 PNG 의 IHDR 와 대부분의 JPEG SOF 가 들어온다
        head = path.open("rb").read(65536)

        if fmt == "png":
            meta: dict[str, object] = _png_meta(head)
        elif fmt == "jpeg":
            meta = _jpeg_meta(head)
        else:
            # tiff · webp · bmp — 헤더 규격이 또 다르다. **안 읽는 것을 안 읽는다고 적는다**
            meta = {"header_parser": "none", "why": f"{fmt} 헤더 파서가 없다"}

        if not meta.get("width"):
            # 🔴 **못 쟀다는 사실을 남긴다.** 0 으로 채우면 "작은 이미지" 로 읽힌다
            meta["size_read"] = "unmeasured"
            meta.setdefault(
                "why", f"{fmt} 헤더에서 크기를 못 읽었다 (앞 64KB 안에 없거나 깨진 파일)")

        return DocumentProfile(
            document_id=document_id, fmt=fmt, size_bytes=size,
            # 이미지 파일 하나가 단위 하나다. 이 파일이 슬라이드에서 왔는지 쪽에서 왔는지는
            # **파일이 모른다** — 그건 코퍼스가 아는 것이고 `pages_to_doc` 이 정한다
            unit="image", unit_count=1,
            # ▲ 아래 둘은 **추정이 아니라 포맷의 성질**이다
            has_text_layer=False,
            empty_text_units=1,          # 텍스트가 없는 단위 = 이 이미지 자신
            has_native_outline=False,
            # 🔴 **헤더가 말하면 담고, 없으면 None.** 앞 판은 "EXIF 를 안 읽는다" 고 적었는데
            # 그건 *"없다"* 와 다른 말이다 — 지금은 `metadata["has_exif"]` 가 그 사실을 가른다
            producer=str(meta.pop("producer")) if meta.get("producer") else None,
            language_hint=None,
            metadata=meta)


__all__ = ["ImageProfiler"]
