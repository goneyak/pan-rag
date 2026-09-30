"""PDF 프로파일러 — 쪽수 · text layer · 북마크 · 생성기.

🔴 **본문을 다 읽지 않는다.** 텍스트 유무만 보고 내용은 버린다. 파싱은 파서의 일이다.
▲ `pypdf` 가 없으면 이 모듈은 적재되지 않는다 — `registry` 가 "미구현" 과
"설치 안 됨" 을 가른다(`./run.sh parts` 가 그 차이를 보여준다).
"""
from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from rag import registry
from rag.profilers.base import ProfilerBase
from rag.schema.profile import DocumentProfile


@registry.register("profiler", "pdf")
class PdfProfiler(ProfilerBase):
    profiler_id = "pdf"

    def can_profile(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def profile(self, path: Path, document_id: str) -> DocumentProfile:
        r = PdfReader(str(path))
        meta = dict(r.metadata or {})

        empty = 0
        any_text = False
        for p in r.pages:
            t = (p.extract_text() or "").strip()
            if t:
                any_text = True
            else:
                empty += 1

        try:
            n_outline = len(r.outline or [])
        except Exception:                 # 손상된 북마크. **모른다고 남긴다**
            n_outline = None

        return DocumentProfile(
            document_id=document_id, fmt="pdf", size_bytes=path.stat().st_size,
            unit="page", unit_count=len(r.pages),
            has_text_layer=any_text, empty_text_units=empty,
            has_native_outline=None if n_outline is None else n_outline > 0,
            producer=str(meta.get("/Producer") or meta.get("/Creator") or "") or None,
            metadata={"outline_entries": n_outline,
                      "creator": str(meta.get("/Creator") or "") or None,
                      "created": str(meta.get("/CreationDate") or "") or None},
        )


__all__ = ["PdfProfiler"]
