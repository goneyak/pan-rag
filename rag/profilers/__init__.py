"""층 0.5 — 프로파일러. **파싱 Recipe 를 고르기 전에 문서를 잰다.**"""
from rag.profilers.base import ProfilerBase
from rag.profilers.image import ImageProfiler              # noqa: F401  의존성 0 — 먼저 올린다

try:                                                       # pypdf 가 없을 수 있다
    from rag.profilers.pdf import PdfProfiler              # noqa: F401  등록 부수효과
except ImportError as e:
    # 🔴 **사유를 남긴다** — 이 패키지 전체가 안 올라오면 **의존성 0 인 이미지 프로파일러까지**
    # 같이 죽는다. 그러면 `parts` 가 "profiler 0" 이라 하고, 그건 거짓이다
    from rag import registry as _registry
    _registry.unavailable["rag.profilers.pdf"] = str(e)

__all__ = ["ProfilerBase", "ImageProfiler"]
