"""축 ③⑥ — 표현과 색인 적격성 (RUNBOOK §3). sidecar 를 낸다, 청크를 안 고친다."""

from __future__ import annotations

from rag.representations.base import EligibilityBase, EnricherBase
from rag.representations.candidates import (CandidateContractError,
                                           assert_conservation,
                                           build_candidates, raw_representation)
from rag.representations.description import DescriptionEnricher
from rag.representations.rules import (RulesEligibility, has_search_path,
                                       unreachable)

__all__ = ["EnricherBase", "EligibilityBase", "DescriptionEnricher",
           "RulesEligibility", "has_search_path", "unreachable",
           # P0-1 — 색인 입력의 단일 진입점
           "build_candidates", "raw_representation", "assert_conservation",
           "CandidateContractError"]
