"""축 ②③④⑤ — 청킹 전략의 계약.

**전략 이름을 문서 유형이 아니라 구조 패턴으로 붙인다** (D-017):

    flow    이어지는 글을 길이로 자른다        — 산문 · 본문
    block   덩어리 하나가 청크 하나            — 표 · 그림 · 슬라이드 · 영역
    record  반복 레코드 하나가 청크 하나       — 표의 행 · QA 쌍 · 폼 항목  (아직 안 만듦)
    whole   파일 전체가 청크 하나              — 짧은 문서                  (아직 안 만듦)

`section_aware` 같은 이름을 안 쓰는 이유 — **경계 출처와 조합 방식이 섞여 있다.**
분리하면 `pdf_outline + flow` · `heading_pattern + flow` · `ppt_layout + block` 이
전부 같은 코드로 나온다.

축 ⑥(색인 적격성)은 여기 없다 — **`Chunk` 에 쓰면 캐시가 깨진다** (D-017).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from rag.chunkers.table_text import serialize as serialize_table
from rag.schema.chunk import Chunk, Span, TokenMeasure, config_hash
from rag.schema.element import Lane, NormalizedElement, Region
from rag.structure.base import DocumentStructure, StructureNode


class ExecutionClass(str, Enum):
    """부품이 무엇을 호출하나. **비용이 아니라 실행 성격이다** (D-019).

    dry-run 이 이걸 보고 경고한다 — "이 Spec 은 청크 1,000개마다 LLM 을 부른다".
    그리고 캐시 무효화 비용이 여기서 갈린다.
    """

    DETERMINISTIC = "deterministic"   # 순수 계산. 재실행이 싸다
    EMBEDDING = "embedding"           # 임베딩 모델 호출
    LLM = "llm"                       # LLM 호출. 가장 비싸고 비결정적일 수 있다

# ── 토큰 추정 ────────────────────────────────────────────────────────────
# ▲ **진짜 토크나이저가 아니다.** bge-m3 는 XLM-R sentencepiece 를 쓰는데 지금 없다.
# 지금 목표는 "청크가 잘리는 형태가 맞나" 이지 "512 가 최적인가" 가 아니다.
# **청크 크기 실험은 진짜 토크나이저를 붙인 뒤로 미룬다** — 추정치로 재면 512 가 512 가 아니다.
# 추정식을 `chunker_config` 에 박아 나중에 무엇으로 쟀는지 추적할 수 있게 한다.
_HANGUL = re.compile(r"[가-힣]")


#: 실측 기본값. **설정으로 덮을 수 있다** — 코퍼스와 런타임의 측정값이지 상수가 아니다 (D-021 ⑤)
#: 2026-09-14 · bge-m3 · 실물 212청크: min 1.41 · 중앙 **1.79** · max 2.98
#: 🔴 **텍스트 성격에 따라 2배 흔들린다**(복합명사 1.41 ↔ 흔한 표현 2.98) —
#: 그래서 **안전 판정에는 못 쓴다.** 임베딩 가능 여부는 게이트가 `truncate=false` 로 정한다
DEFAULT_CHARS_PER_TOKEN = 1.79


def span_of(els: list[NormalizedElement],
            regions: list[Region] | None = None) -> Span:
    """element 목록 → `Span`. **위치 계산을 한 자리에 모은다.**

    전략 5종이 각자 `min(pages)`/`max(pages)` 를 하고 있었다. `page_no` 가
    optional 이 되면서 그 다섯 곳이 전부 `None` 에 터질 자리가 됐고,
    한 곳이라도 빠뜨리면 **포맷을 바꾼 순간 청킹이 죽는다.**
    """
    # 🔴 **위치 없는 element 는 범위 계산에서 빠진다** (P-064 ⑥ · 3d). 위치가 없으면 unit 도 뜻이 없다 —
    # 그 unit 으로 "섞였다" 를 판정하면 쪽 모르는 element 하나가 옆 청크를 통째로 죽인다.
    # 범위를 **넓히지도 좁히지도 않는다** — 모르는 것은 범위에 아무 말도 안 한다
    located = [e for e in els if e.locator is not None]
    units = {e.unit for e in located}
    if len(units) > 1:
        # 한 청크가 쪽과 슬라이드를 섞으면 span 의 min/max 가 뜻을 잃는다
        raise ValueError(f"한 청크에 unit 이 섞였다: {sorted(units)}")
    els_for_unit = located or els

    pages = [e.page_no for e in els if e.page_no is not None]
    refs = [e.ref for e in els if e.ref]
    return Span(
        unit=els_for_unit[0].unit,
        page_start=min(pages) if pages else None,
        page_end=max(pages) if pages else None,
        # 🔴 **정수 순번이 있어도 ref 를 버리지 않는다** `[실측 2026-09-16]`.
        # 전에는 pages 가 있으면 ref 를 None 으로 만들어서, 슬라이드 범위는 남고
        # **어느 도형이었는지가 사라졌다.** 두 축은 같이 산다.
        # ▲ 여러 ref 를 잇는 형식은 코퍼스 자유다 — 범위를 **좁히지 않는 것**만 지킨다
        external_ref="|".join(refs) if refs else None,
        regions=[r for r in (regions if regions is not None
                             else [e.region for e in els]) if r is not None],
    )


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """글자수 기반 근사. **청킹 크기 정책용이다. 안전 판정용이 아니다.**"""
    return max(1, round(len(text or "") / chars_per_token))


def estimator_tag(chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> str:
    """`Chunk.chunker_config` 에 남는 표시. **무엇으로 쟀는지 추적할 수 있어야 한다.**"""
    return f"chars_per_token={chars_per_token:g}"


TOKEN_ESTIMATOR = estimator_tag()     # 기본값을 쓸 때의 표시


class ChunkerBase(ABC):
    """전략 하나. `registry.register("chunker", <이름>)` 로 등록한다.

    입력이 `NormalizedElement[]` + `DocumentStructure` 인 게 요점이다 —
    **파서가 무엇이었는지, 포맷이 무엇인지 청커는 모른다.**
    """

    #: 이 전략이 만드는 청크의 `chunker_id`
    chunker_id: str

    #: 로직 판. **고치면 올린다** — 안 올리면 바뀐 코드가 옛 캐시에 히트한다 (D-022 ③)
    version: str = "1"

    #: 무엇을 호출하나. 기본은 순수 계산 — LLM·임베딩을 쓰는 전략이 스스로 올린다
    execution_class: ExecutionClass = ExecutionClass.DETERMINISTIC

    @abstractmethod
    def chunk(self, elements: list[NormalizedElement],
              structure: DocumentStructure,
              node: StructureNode,
              cfg: dict[str, Any]) -> list[Chunk]:
        """한 뼈대 노드에 속한 요소들을 청크로 만든다.

        `node` 단위로 부르는 이유 — **경계를 넘지 않는 것이 기본**이고,
        넘어야 할 때(축 ⑤)는 호출부가 정한다. 전략이 뼈대를 돌아다니지 않는다.
        """

    # ── 하위 전략이 같이 쓰는 것 ────────────────────────────────────────
    #: 🔴 **설정이 아니라 입력이다.** 해시에서 뺀다 (D-022 ③).
    #:
    #: - `section_path`·`context_pool`·`structure_sources`·`lane` — 노드·레인마다 다르다.
    #:   같은 규칙인데 매번 다른 해시가 나오면 캐시가 무의미해진다
    #: - `run_id` — **provenance 용이지 캐시 identity 가 아니다.** 넣으면 같은 설정을
    #:   재실행할 때마다 전부 미스난다 (실증: run_id 만 바꿔도 해시가 달라졌다)
    INPUT_KEYS = ("section_path", "context_pool", "structure_sources", "lane", "run_id")

    def _resolved_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """**저장하는 config 와 해시 대상이 같아야 한다.**

        예전에는 `chunker_config` 에 `token_estimator` 를 넣고 해시는 그것 없이 쟀다 —
        필드명이 "config 의 해시" 라고 말하는데 실제로는 **부분집합 해시**라
        불일치 검증이 불가능했다.
        """
        resolved = {k: v for k, v in cfg.items() if k not in self.INPUT_KEYS}
        resolved["token_estimator"] = estimator_tag(
            float(cfg.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN)))
        return resolved

    def _lane_of(self, cfg: dict[str, Any], default: Lane) -> Lane:
        """**레인은 router 가 정한다** (D-017). 전략이 박지 않는다.

        호출부가 `cfg["lane"]` 로 넘긴다. 없으면 전략의 기본값 —
        `whole` 을 slide 에, `record` 를 QA 쌍에 쓰는 순간 하드코딩은 깨진다.
        """
        v = cfg.get("lane")
        return Lane(v) if v is not None else default

    def _provenance(self, cfg: dict[str, Any], node_id: str,
                    sources: list[str] | None = None) -> dict[str, Any]:
        """모든 전략이 같은 모양으로 남기는 파생 출처 (D-022 ③④)."""
        resolved = self._resolved_config(cfg)
        return {
            "chunker_id": self.chunker_id,
            "chunker_version": self.version,
            "chunker_config": resolved,
            "chunker_config_hash": config_hash(resolved),   # 저장한 것과 같은 대상
            "run_id": cfg.get("run_id"),                    # provenance 로만 남는다
            "structure_node_id": node_id,
            "structure_sources": list(sources or cfg.get("structure_sources") or []),
        }

    @staticmethod
    def _measure(text: str, cpt: float) -> TokenMeasure:
        """**청킹 시점 기준**의 토큰 측정. 실제 임베딩 토큰이 아니다 (D-022 ②)."""
        return TokenMeasure(value=estimate_tokens(text, cpt), method="estimated",
                            estimator="chars_per_token", chars_per_token=cpt)

    @staticmethod
    def _text_of(e: NormalizedElement) -> str:
        """요소의 본문. **표는 직렬화 정본을 거친다**, 그림은 추출 텍스트.

        🔴 **HTML 을 그대로 넣지 않는다** — `block` 은 태그째, `record` 는 벗긴 채
        넣고 있었다. 그러면 두 전략 비교가 **입도 차이인지 직렬화 차이인지** 구분이 안 된다.
        원본 `table_html` 은 `NormalizedElement` 에 그대로 남는다.

        **`description` 은 쓰지 않는다** — 원문이 아니라 파서 생성문이다 (D-015).
        """
        if e.table_html:
            return serialize_table(e.table_html)
        return e.text or ""
