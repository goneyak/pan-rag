"""층 8 — 생성. **근거를 받아 답을 만든다.**

🔴 **생성기와 채점기(judge)를 같은 모델로 쓰지 않는다** — 자기 답을 자기가 채점하면
점수가 부풀려진다. 런 기록에 두 모델을 다 남겨 나중에 확인할 수 있게 한다.
"""

from rag.generators.base import (AnswerResult, ContextChunk,          # noqa: F401
                                 GeneratorBase)
from rag.generators.databricks_chat import DatabricksChatGenerator    # noqa: F401
