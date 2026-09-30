"""골든셋 평가 층. **코퍼스 어휘를 모른다** — 값은 전부 `corpus/` 의 정의 파일이 갖는다.

    catalog.py   코퍼스 정의를 읽어 문항을 검증한다
    loader.py    status/split 관문 · 봉인 해제 기록   (지금 여기까지)
    retrieval.py 검색기 주입 · case 단위 채점          (지금 여기까지)
    compare.py   A/B paired 비교 · fixed/regressed    (미구현)
"""

from rag.evaluation.catalog import (CorpusCatalog, EvidencePolicy, Severity,
                                    Violation, validate_cases)
from rag.evaluation.loader import LoadResult, load_golden
from rag.evaluation.selection import (GoldenSelectionSpec,      # noqa: F401
                                      load_selected_golden)
from rag.evaluation.retrieval import (CaseResult, EvidenceHit, FailureStage, Hit,
                                      RunResult, match_evidence, score_case, score_cases)

__all__ = ["CorpusCatalog", "EvidencePolicy", "Severity", "Violation", "validate_cases",
           "load_golden", "LoadResult", "GoldenSelectionSpec", "load_selected_golden",
           "score_cases", "score_case", "match_evidence", "Hit", "CaseResult",
           "EvidenceHit", "RunResult", "FailureStage"]
