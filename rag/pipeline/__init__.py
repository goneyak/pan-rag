"""층 5 — 뼈대. **구성을 선언으로 받고 순서는 코드가 정한다.**

`eval_run`·`answer_run`·`fail_diag` 에 복사돼 있던 배선을 이 하나로 모은다.
🔴 순서 규약(D-033)이 `PipelineSpec.stage_order()` 에 있고
`assert_order_valid()` 가 **실행 전에** 위반을 터뜨린다.
"""

from rag.pipeline.dedup import content_key, dedup_exact          # noqa: F401
from rag.pipeline.runner import QueryPipeline                    # noqa: F401
from rag.pipeline.spec import PipelineSpec                       # noqa: F401
from rag.pipeline.trace import RunTrace, Span, SpanKind          # noqa: F401
