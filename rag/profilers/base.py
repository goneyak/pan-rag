"""프로파일러 어댑터의 계약. **파싱하기 전에, 싸게, 결정적으로.**"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from rag.schema.profile import DocumentProfile


class ProfilerBase(ABC):
    """문서 하나를 잰다. `registry.register("profiler", <이름>)` 로 등록한다.

    🔴 **파싱을 하지 않는다.** 여기서 본문을 다 읽으면 파싱을 두 번 하는 셈이고,
    프로파일이 *"파싱 Recipe 를 고르는 근거"* 라는 자리를 잃는다.
    """

    profiler_id: str = "base"

    @abstractmethod
    def can_profile(self, path: Path) -> bool:
        ...

    @abstractmethod
    def profile(self, path: Path, document_id: str) -> DocumentProfile:
        """못 재는 값은 **None 으로 둔다.** 추측해서 채우지 않는다."""


__all__ = ["ProfilerBase"]
