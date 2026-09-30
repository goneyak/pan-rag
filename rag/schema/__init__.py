"""모듈 사이 계약.

    SourceSnapshot → RawDocument → ParsedArtifact[] → (Selection/Fusion) → NormalizedElement[]
                → Chunk[] → IndexedChunk[] → RetrievalResult → EvaluationResult

각 층은 아래 층의 필드 이름만 알면 된다. 파서를 바꿔도 이 모양은 안 바뀐다 —
그게 "교체 가능"의 뜻이다.

`ValidationResult` 는 층이 아니라 **층 사이에 끼는 관문**이다. parsing·normalization·
chunking·indexing 어디서든 같은 모양으로 나온다.
"""

from rag.schema.snapshot import (Governance, Sensitivity, SourceFile,  # 층 0 — RUNBOOK §0
                                 SourceSnapshot, derive_snapshot_id, file_hash)
from rag.schema.document import ParsedArtifact, ParsedBlock, ParserStatus, RawDocument, RawPage
from rag.schema.element import (
    Region,
    ElementType,
    Lane,
    NormalizedElement,
    Normalization,
    Provenance,
    ProvenanceSource,
    SourceRole,
)
from rag.schema.chunk import (Chunk, Lineage, RefinementRef, Span, TokenMeasure,
                              config_hash, content_hash)
from rag.schema.embedding import EmbeddingResult, input_hash
from rag.schema.index import IndexedChunk
from rag.schema.retrieval import Query, RetrievalHit, RetrievalResult
from rag.schema.validation import ValidationCheck, ValidationResult, ValidationStage, ValidationStatus
from rag.schema.evaluation import EvaluationResult

__all__ = [
    "SourceSnapshot", "SourceFile", "Governance", "Sensitivity",
    "derive_snapshot_id", "file_hash",
    "RawDocument", "RawPage", "ParsedArtifact", "ParsedBlock", "ParserStatus",
    "NormalizedElement", "Region", "Provenance", "ProvenanceSource", "SourceRole",
    "Normalization", "ElementType", "Lane",
    "Chunk", "TokenMeasure", "RefinementRef", "EmbeddingResult", "input_hash", "Span", "Lineage",
    "IndexedChunk",
    "Query", "RetrievalResult", "RetrievalHit",
    "ValidationResult", "ValidationCheck", "ValidationStage", "ValidationStatus",
    "EvaluationResult",
]
