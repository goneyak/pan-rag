"""실험 1건의 정의.

    ExperimentSpec  = 내가 무엇을 실험하겠다고 **선언**했는가   (사람이 쓴다. YAML)
    RunManifest     = 실제로 무엇이 **실행**됐는가              (기계가 쓴다. JSON)

**이 둘을 섞지 않는 것이 요점이다.** 선언 문서에 실행 결과를 되쓰면
(`code_rev: "(런 시점에 채움)"` 같은 것) 실험 기록이 오염된다 — 나중에 그 YAML 을 보고
"내가 이걸 선언했던가, 시스템이 채운 건가" 를 구분할 수 없다.

**재현성의 진짜 닻은 RunManifest 다.**
"""

from rag.contract.experiment import (
    ChunkerLaneSpec,
    EmbeddingSpec,
    ExperimentSpec,
    FusionSpec,
    IndexSpec,
    NormalizerSpec,
    ParserLaneSpec,
    ParsersSpec,
    RetrieverSpec,
    SelectionPolicy,
    load_spec,
)
from rag.contract.manifest import RunManifest, RunStatus

__all__ = [
    "ExperimentSpec", "load_spec",
    "ParsersSpec", "ParserLaneSpec", "SelectionPolicy",
    "NormalizerSpec", "ChunkerLaneSpec",
    "EmbeddingSpec", "IndexSpec", "RetrieverSpec", "FusionSpec",
    "RunManifest", "RunStatus",
]
