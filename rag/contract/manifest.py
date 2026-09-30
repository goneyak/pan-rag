"""`RunManifest` — 기계가 쓰는 실행 기록. **재현성의 진짜 닻.**

Spec 은 "무엇을 하겠다", Manifest 는 "무엇이 실제로 돌았다". 둘이 다를 수 있고,
**다른 그 지점이 대부분의 버그다** — 예: Spec 에 `bge-m3` 라고 썼는데 Ollama 가
`bge-m3:567m-fp16` 을 줬다 (D-006 에서 밟은 함정).

손으로 쓰지 않는다. 런이 채운다. CLAUDE.md 실험규칙 4 — 결과 표는 손으로 쓰지 않는다.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from rag.schema.document import StrictModel


class RunStatus(str, Enum):
    DRY_RUN = "dry_run"       # 대조만 하고 호출 없이 끝냈다 (CLAUDE.md 실험규칙 6)
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    ABORTED = "aborted"        # 사람이 멈췄다. failed 와 구분한다


class RunManifest(StrictModel):
    """런 하나의 실제 기록."""

    run_id: str                           # "EXP-001.r03" — Spec 하나에 런 여럿
    experiment_id: str
    spec_path: str
    spec_hash: str                        # Spec 파일 내용 해시. Spec 이 바뀌면 다른 런이다

    status: RunStatus
    started_at: datetime
    finished_at: datetime | None = None
    duration_sec: float | None = None

    # ── 코드와 환경 ──────────────────────────────────────────────────────
    git_commit: str | None = None         # None = git 밖에서 돌렸다. 그것도 사실이다
    git_dirty: bool | None = None         # ★ dirty 면 commit 만으로 재현이 안 된다
    schema_version: str                   # rag.__schema_version__. 계약이 바뀌면 올라간다
    python_version: str
    platform: str

    # ── 해결된 값 — Spec 의 느슨한 선언이 무엇으로 확정됐나 ───────────────
    resolved: dict[str, Any] = Field(default_factory=dict)
    # {"embedding_model": "bge-m3:latest", "embedding_digest": "sha256:...",
    #  "embedding_dim": 1024, "parser_versions": {"pypdf": "5.1.0"}}
    # ★ 이 dict 가 Manifest 의 존재 이유다

    # ── 실적 ─────────────────────────────────────────────────────────────
    counts: dict[str, int] = Field(default_factory=dict)
    # {"documents": 5, "parsed_artifacts": 10, "elements": 4210, "chunks": 1180}
    validation_summary: dict[str, str] = Field(default_factory=dict)
    # {"parsing": "pass", "normalization": "warn", "chunking": "pass"}
    # 상세는 ValidationResult 로 따로 남는다 — 원문과 채점을 한 테이블에 섞지 않는다
    artifacts: dict[str, str] = Field(default_factory=dict)
    # 산출물 경로. {"chunks": "index/EXP-001.r03/chunks.jsonl"}
    error: str | None = None

    @model_validator(mode="after")
    def _terminal_status_needs_end(self) -> RunManifest:
        terminal = {RunStatus.DONE, RunStatus.FAILED, RunStatus.ABORTED, RunStatus.DRY_RUN}
        if self.status in terminal and self.finished_at is None:
            raise ValueError(f"status={self.status.value} 인데 finished_at 이 없다")
        if self.status is RunStatus.FAILED and not self.error:
            raise ValueError("status=failed 인데 error 가 비었다 — 조용한 실패 금지")
        if self.status is RunStatus.RUNNING and self.finished_at is not None:
            raise ValueError("status=running 인데 finished_at 이 있다")
        return self

    @model_validator(mode="after")
    def _dry_run_has_no_counts(self) -> RunManifest:
        # dry-run 이 산출물 건수를 적으면 실전 런과 구분이 안 된다
        if self.status is RunStatus.DRY_RUN and self.counts:
            raise ValueError("dry_run 인데 counts 가 있다 — 실제로 돌린 것 아닌가")
        return self

    @model_validator(mode="after")
    def _dirty_tree_is_flagged(self) -> RunManifest:
        # commit 은 적었는데 dirty 여부를 안 적으면 "이 커밋으로 재현된다" 가 거짓이 된다
        if self.git_commit and self.git_dirty is None:
            raise ValueError("git_commit 이 있으면 git_dirty 를 함께 적는다")
        return self
