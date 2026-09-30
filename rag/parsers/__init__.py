"""층 1~2 — 파서 어댑터. `registry` 가 이름으로 고른다.

▲ **무거운 의존성을 가진 파서는 import 실패를 삼킨다** — `registry.load_builtins()` 가
그 사실을 `unavailable` 에 남기고, `./run.sh parts` 가 **"미구현" 과 "설치 안 됨" 을 가른다.**
하나가 없다고 파서 전체가 안 올라오면 아무것도 못 한다.
"""
from rag.parsers.base import ParserBase
from rag.parsers.dbx_json import DatabricksJsonParser      # noqa: F401  등록 부수효과
from rag.parsers.markdown import MarkdownParser            # noqa: F401  등록 부수효과

try:                                                       # databricks-sdk 가 없을 수 있다
    from rag.parsers.databricks import DatabricksParser    # noqa: F401
except ImportError as e:
    # 🔴 **사유를 실제로 남긴다** `[실측 2026-09-17]` — 전에는 `pass` 로 삼켰고,
    # 이 파일의 머리말만 *"사유는 registry 가 남긴다"* 고 **사실이 아닌 말**을 했다.
    # `registry.unavailable` 은 `_BUILTIN_MODULES` 의 실패만 담는데 `rag.parsers` 는
    # **정상 적재**되므로 이 실패는 어디에도 안 남았다.
    # ⇒ *"파서가 없다(미구현)"* 와 *"설치 안 됨"* 이 뭉개진다 — `parts` 가 가르려던 바로 그것
    from rag import registry as _registry
    _registry.unavailable["rag.parsers.databricks"] = str(e)

try:                                                       # beautifulsoup4 / lxml 이 없을 수 있다
    from rag.parsers.html import HtmlParser                # noqa: F401  등록 부수효과
except ImportError as e:
    # 위 databricks 와 같은 이유로 **사유를 남긴다** — "미구현" 과 "설치 안 됨" 을 가른다
    from rag import registry as _registry
    _registry.unavailable["rag.parsers.html"] = str(e)

__all__ = ["ParserBase", "MarkdownParser", "DatabricksJsonParser"]
