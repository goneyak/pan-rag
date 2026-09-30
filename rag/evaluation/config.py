"""Evaluation config — **judge(채점기) 구성은 recipe 밖이다** (P-063 backlog · 이월 "judge 구성").

recipe 는 *답을 만드는* 구성이고, 이건 *답을 재는* 구성이다. 같은 파일에 두면 채점기를 바꿀 때마다 recipe 해시가
바뀌어 "답이 달라졌나" 와 "잣대가 달라졌나" 가 섞인다. 그래서 **따로 선언하고 따로 해시**한다 — judge 런 산출물에
`_evaluation`(구성 + `evaluation_hash`)이 실려, 두 judge 런이 같은 잣대였는지 값으로 답한다.

▲ 실제 LLM judge 호출은 여기 없다(거버넌스). 이 파일은 구성과 정체성만이다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from rag.schema.document import StrictModel


class EvaluationConfig(StrictModel):
    judge_model: str = Field(min_length=1)
    judge_max_tokens: int = Field(ge=1)          # C-16: 추론형 judge 는 2048 이상
    scorer: Literal["legacy", "rule_numeric"] = "legacy"   # 채점기 교체 결단은 사용자 몫 — 기본은 지금 것
    judge_prompt_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    # 🔴 judge 프롬프트 본문 해시 — judge_run 이 자기 SYSTEM/USER 로 계산해 대조한다. None = 대조 안 함(선언 안 됨)

    @classmethod
    def load(cls, path: Path) -> EvaluationConfig:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: 매핑이 아니다")
        return cls(**data)

    def evaluation_hash(self) -> str:
        canon = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def to_artifact(self) -> dict[str, Any]:
        return {**self.model_dump(), "evaluation_hash": self.evaluation_hash()}


__all__ = ["EvaluationConfig"]
