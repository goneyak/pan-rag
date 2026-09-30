"""층 4-a — 질의 전처리. **검색 앞에 선다.**

질의가 *"어느 범위에서"* 를 말하고 있는지는 **코퍼스 어휘**의 문제다 —
그래서 정규식·어휘는 설정 파일이 갖고, 뽑는 방식(추출·범위·상대참조)만 여기 있다.
"""

from rag.query.base import FilterPlan, ResolvedFilter          # noqa: F401
from rag.query.filters import AxisSpec, FilterResolver         # noqa: F401
from rag.query.rewrite import (QueryRewriter, RewriteStep,     # noqa: F401
                              RewrittenQuery)
