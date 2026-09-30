"""`ExperimentSpec` — 사람이 쓰는 선언 문서.

**여기에 실행 결과를 쓰지 않는다.** git commit, 해결된 모델 태그, 시각, 소요 시간은
전부 `RunManifest` 쪽이다. Spec 은 "무엇을 실험하겠다" 만 말한다.

CLAUDE.md 실험규칙 1 — **한 번에 한 레버만.** 두 Spec 의 `diff` 가 한 곳이어야 한다.
그래서 모든 축을 파일로 빼 두었다 (변수를 코드에 박으면 diff 가 안 된다).
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, model_validator

from rag.schema.document import StrictModel
from rag.schema.element import ElementType, Lane


# ── 파서 ─────────────────────────────────────────────────────────────────
class OnAllFailed(str, Enum):
    """fallback 체인이 전부 실패했을 때."""

    RAISE = "raise"            # 멈춘다. 기본값이어야 한다
    SKIP_LANE = "skip_lane"    # 이 레인만 버리고 간다. **기록은 남는다**
    # `ignore` 는 두지 않는다 — 조용히 빈 문자열을 뱉는 경로를 계약에서 원천 차단한다


class ParserLaneSpec(StrictModel):
    """레인 하나의 파서 체인. **스칼라가 아니라 순서다** (PLAN §4③)."""

    chain: list[str] = Field(min_length=1)   # ["pypdf", "deepdoc"] — 1차 실패 → 2차 → 실패
    on_all_failed: OnAllFailed = OnAllFailed.RAISE
    config: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # 파서별 설정. {"pypdf": {"extract_images": false}}


class SelectionPolicy(StrictModel):
    """**파서 선택·융합 정책.** `ParsedArtifact[]` 에서 `NormalizedElement[]` 로 가는 규칙.

    이게 없으면 파서를 여럿 돌려놓고 무엇을 채택하는지가 코드에 숨는다.
    지금 이 코퍼스에서는 `paragraph → pypdf`, `table → deepdoc` 이다 (G-02).
    나중에 같은 표를 DeepDOC 과 MinerU 가 둘 다 읽으면 여기서 우선순위가 갈린다.
    """

    by_element_type: dict[ElementType, list[str]] = Field(default_factory=dict)
    # {paragraph: [pypdf, deepdoc], table: [deepdoc], figure: [vlm]}
    # 목록 순서가 우선순위다. 앞의 파서가 그 유형을 못 냈으면 다음으로 내려간다

    layout_source: str | None = None
    # 좌표(Region)를 누가 주나. 텍스트 제공자와 다를 수 있다 —
    # 본문 텍스트는 pypdf, 좌표는 deepdoc 같은 구성. Provenance.sources[] 가 이것을 받는다

    on_conflict: str = "first_wins"
    # 같은 유형에 두 파서가 다 냈을 때. first_wins | longest_text | raise
    # 지금은 first_wins. 무엇이 더 나은지는 재봐야 안다

    @model_validator(mode="after")
    def _not_empty(self) -> SelectionPolicy:
        if not self.by_element_type:
            raise ValueError("by_element_type 이 비었다 — 무엇을 채택할지 선언되지 않았다")
        return self


class ParsersSpec(StrictModel):
    """파서 축 전체."""

    lanes: dict[Lane, ParserLaneSpec] = Field(min_length=1)
    selection: SelectionPolicy

    @model_validator(mode="after")
    def _selection_refers_to_declared_parsers(self) -> ParsersSpec:
        # 선언하지 않은 파서를 선택 정책이 가리키면 런타임에 조용히 빈 결과가 나온다
        declared = {p for lane in self.lanes.values() for p in lane.chain}
        for etype, prefs in self.selection.by_element_type.items():
            unknown = [p for p in prefs if p not in declared]
            if unknown:
                raise ValueError(
                    f"selection[{etype.value}] 이 선언 안 된 파서를 가리킨다: {unknown}"
                )
        if self.selection.layout_source and self.selection.layout_source not in declared:
            raise ValueError(f"layout_source={self.selection.layout_source} 가 선언되지 않았다")
        return self


# ── 정규화 — 이 프로젝트의 핵심 실험 레버 ────────────────────────────────
class NormalizerSpec(StrictModel):
    """정규화 규칙 목록. **순서가 의미를 갖는다.**

    파서만 비교하고 정규화를 고정하면 원인 분석이 틀어진다 — G-01(띄어쓰기 소실)이
    BM25 점수를 직접 바꾸기 때문이다(G-07). 독립 변수로 둔다.
    """

    rules: list[str] = Field(default_factory=list)
    # 빈 리스트도 유효한 선언이다 — "정규화 없음" 기준선을 뜨려면 이게 필요하다
    keep_before_text: bool = True
    # 원문 보관. 끄면 NormalizedElement.text_before_normalization 이 비고,
    # 그러면 규칙이 문장을 망가뜨렸을 때 되돌릴 수 없다. 기본은 켬
    config: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _no_duplicate_rules(self) -> NormalizerSpec:
        # 같은 규칙을 두 번 돌리면 changed_chars 통계가 거짓이 된다
        dup = {r for r in self.rules if self.rules.count(r) > 1}
        if dup:
            raise ValueError(f"정규화 규칙 중복: {sorted(dup)}")
        return self


# ── 청킹 — 레인별 (PLAN §4②) ────────────────────────────────────────────
class RetrievalTopology(str, Enum):
    """축 ⑦ — 검색 단위와 반환 단위의 관계 (D-019).

    **Spec 이 선언하고 청커가 지킨다.** 선언 없이 청커가 부모를 만들면
    "왜 청크가 트리인가" 가 설정 어디에도 안 남는다.
    """

    FLAT = "flat"                  # 지금. 검색 단위 = 반환 단위
    PARENT_CHILD = "parent_child"  # 작게 검색하고 부모를 반환 (small-to-big)
    SENTENCE_WINDOW = "sentence_window"   # 문장으로 검색하고 앞뒤를 붙여 반환
    AUTO_MERGE = "auto_merge"      # 형제가 여럿 걸리면 부모로 승격
    HIERARCHICAL = "hierarchical"  # 여러 층을 동시에 색인


class ChunkerLaneSpec(StrictModel):
    """레인 하나의 청킹 설정.

    `params` 가 자유 dict 인 이유: **레인마다 축이 다르다.** prose 는 `target_tokens`,
    table 은 `unit: row` — 공통 필드로 묶으면 표에 `target_tokens` 를 강요하게 되고
    그게 "전역 chunk_size" 와 같은 오답이다.
    """

    id: str                               # flow | block | record | whole (구조 패턴, D-017)
    params: dict[str, Any] = Field(default_factory=dict)
    topology: RetrievalTopology = RetrievalTopology.FLAT   # 축 ⑦
    section_source: str | None = None     # pdf_outline | heading_heuristic | none
    # C-02: 5판본 전부 북마크가 있으므로 pdf_outline 을 1순위로 쓸 수 있다


class RefinerSpec(StrictModel):
    """정제 부품 하나 (D-020).

    **레인별 dict 가 아니라 순서 있는 목록인 이유** — 정제는 청킹 뒤에 오는
    파이프라인 단계지 레인별 설정이 아니다. 어느 레인에 걸지는 부품이 `params` 로
    받는다(`overlap` 은 기본 prose 만). 그리고 **여러 정제가 연쇄될 수 있고
    순서가 결과를 바꾼다** — balanced split 뒤의 overlap 과 그 반대는 다르다.

    비어 있으면 정제 없음. **그 상태가 지금까지의 동작이다** — 기본값이 거동을 안 바꾼다.
    """

    id: str                               # overlap | balanced_split | ...
    params: dict[str, Any] = Field(default_factory=dict)


# ── 임베딩·인덱스·검색 ──────────────────────────────────────────────────
class EmbeddingSpec(StrictModel):
    """임베딩 선언.

    `model` 은 **느슨하게 써도 된다** (`bge-m3`). 해결된 태그와 digest 는 RunManifest 가
    기록한다. 대신 `--dry-run` 이 해결까지 해서 보여줘야 한다 — 실전 런에 들어가서야
    태그가 다른 걸 알면 색인 3시간이 날아간다 (D-006 에서 밟은 종류의 함정).
    """

    model: str
    provider: str                         # ollama | databricks | local
    endpoint: str | None = None
    batch_size: int = Field(default=16, ge=1)

    # ── 한도 — **모델이 말하는 값과 런타임이 주는 값을 둘 다 둔다** (D-021) ──
    max_input_tokens: int | None = Field(default=None, ge=1)
    # 선언값(참고). 실제로 쓰는 값은 런타임 탐침으로 해결해 Manifest 에 남긴다 —
    # bge-m3 는 `/api/tags` 가 8192 라고 하는데 실제로는 **2048 에서 잘렸다**(D-021 ①).
    # None = 모른다. **0 이나 기본값을 넣지 않는다** — 모르는 것과 무한은 다르다

    allow_truncation: bool = False
    # 🔴 **기본이 금지다.** 넘으면 잘라서 계속 가는 게 아니라 **FAIL 이어야 한다** —
    # 잘린 청크는 색인에 들어가고 검색에서 조용히 틀린다. 켜려면 의식적으로 켠다

    representations: list[str] = Field(default_factory=lambda: ["dense"])
    # dense | sparse | colbert — **런타임이 낼 수 있어야 한다.**
    # `Ollama + colbert` 같은 불가능 조합은 dry-run 이 막는다(제약 그래프를 코드로)

    # ── 무엇을 벡터로 만드나 · 무엇을 앞에 붙이나 (D-023) ────────────────
    input_source: str = "content"
    # content | content_raw | summary | synthetic_question ...
    # 🔴 **같은 청크·같은 모델이어도 이게 다르면 벡터가 완전히 다르다** → 재임베딩 축이다.
    # 암묵적으로 `content` 를 쓰고 있었는데, **"기본값이라 안 붙었다" 와 "정책상 그렇다" 는
    # 다르다.** 첫 artifact 를 만들기 전에 명시한다

    document_prefix: str = ""
    query_prefix: str = ""
    # 모델별 정책이지 전역 규칙이 아니다 — E5·Arctic 계열은 붙여야 하고 **bge-m3 는 안 붙인다.**
    # 🔴 **빈 문자열을 명시적으로 저장한다** — "설정이 없어서 안 붙었다" 와
    # "안 붙이기로 정했다" 를 구분해야 한다.
    # 실측(2026-09-14): bge-m3 에 `"query: "` 를 붙이니 cosine 이 **0.79** 로 떨어졌다 —
    # 한쪽에만 붙이면 검색이 조용히 나빠진다


class IndexSpec(StrictModel):
    id: str
    dense: dict[str, Any] = Field(default_factory=dict)     # {store, metric}
    sparse: dict[str, Any] = Field(default_factory=dict)    # {store, tokenizer}
    filterable: list[str] = Field(default_factory=list)
    # **필터를 걸겠다고 선언하는 자리.** 여기 없는 필드는 IndexedChunk.filterable 에
    # 올라가지 않고, 따라서 검색에서 조건으로 쓸 수 없다


class FusionSpec(StrictModel):
    method: str = "rrf"                   # rrf | weighted_sum | none
    k: int = Field(default=60, ge=1)       # RRF 상수
    dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class RetrieverSpec(StrictModel):
    mode: str = "hybrid"                  # dense | sparse | hybrid
    dense_k: int = Field(default=20, ge=1)
    sparse_k: int = Field(default=20, ge=1)
    fusion: FusionSpec = Field(default_factory=FusionSpec)
    final_k: int = Field(default=10, ge=1)
    version_policy: str = "prefer_explicit_then_latest"
    # 판본 해석 정책 (G-13~G-15). explicit_only | prefer_explicit_then_latest | all_editions

    @model_validator(mode="after")
    def _final_k_within_candidates(self) -> RetrieverSpec:
        # 후보보다 많이 뽑으라고 하면 조용히 적게 나오고, 그 사실이 안 보인다
        pool = 0
        if self.mode in ("dense", "hybrid"):
            pool += self.dense_k
        if self.mode in ("sparse", "hybrid"):
            pool += self.sparse_k
        if self.final_k > pool:
            raise ValueError(f"final_k({self.final_k}) > 후보 합({pool})")
        return self

    @model_validator(mode="after")
    def _mode_matches_index_usage(self) -> RetrieverSpec:
        if self.mode == "hybrid" and self.fusion.method == "none":
            raise ValueError("mode=hybrid 인데 fusion.method=none — 무엇으로 합치나")
        return self


class CorpusSpec(StrictModel):
    dataset_id: str
    documents: list[str] = Field(min_length=1)
    content_hashes_verified: bool = True
    # 파일이 바뀌었으면 런 전에 멈춘다. 코퍼스가 바뀐 채로 비교하면 실험이 무효다


# ── Spec 전체 ───────────────────────────────────────────────────────────
class ExperimentSpec(StrictModel):
    """실험 1건의 선언. YAML 한 장이 이것으로 온다."""

    experiment_id: str
    created: date
    question: str = Field(min_length=1)   # 무엇을 배우려는가 — 비워둘 수 없다
    hypothesis: str = Field(min_length=1)
    baseline: str | None = None           # 무엇과 비교하나. D-009 되돌릴 조건이 이걸 요구한다

    corpus: CorpusSpec
    seed: int = 42

    parsers: ParsersSpec
    normalizer: NormalizerSpec
    chunker: dict[Lane, ChunkerLaneSpec] = Field(min_length=1)
    refiner: list[RefinerSpec] = Field(default_factory=list)   # 축: 정제 (D-020)
    embedding: EmbeddingSpec
    index: IndexSpec
    retriever: RetrieverSpec
    reranker: dict[str, Any] = Field(default_factory=lambda: {"id": "none"})
    generator: dict[str, Any] = Field(default_factory=lambda: {"id": "none"})
    evaluation: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _lanes_line_up(self) -> ExperimentSpec:
        # 파서는 도는데 청커가 없는 레인이 있으면 그 레인 산출물이 조용히 버려진다
        parser_lanes = set(self.parsers.lanes)
        chunker_lanes = set(self.chunker)
        if parser_lanes != chunker_lanes:
            raise ValueError(
                f"레인이 어긋난다 — parsers={sorted(l.value for l in parser_lanes)} "
                f"chunker={sorted(l.value for l in chunker_lanes)}"
            )
        return self

    @model_validator(mode="after")
    def _no_runtime_fields(self) -> ExperimentSpec:
        # Spec 에 실행 결과를 되쓰는 것을 막는다. extra="forbid" 가 이미 막지만,
        # 왜 막는지가 코드에 남아야 다음 사람이 필드를 추가하지 않는다.
        # git_commit · model_digest · started_at · duration 은 전부 RunManifest 다
        return self


def load_spec(path: str | Path) -> ExperimentSpec:
    """YAML 한 장을 Spec 으로. 검증은 Pydantic 이 한다.

    오타 난 필드는 `extra="forbid"` 로 여기서 터진다 — "설정을 바꿨는데 결과가
    안 변한다" 를 런타임까지 끌고 가지 않는다.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: YAML 최상위가 매핑이 아니다")
    return ExperimentSpec.model_validate(raw)


# ── 필드 상태 (P0-2 2e) ─────────────────────────────────────────────────
class FieldStatus(str, Enum):
    """`ExperimentSpec` 필드가 **실행에 닿는가.** 🔴 이 Spec 은 실행 러너가 **읽지 않는다** —
    검증기(`validate.py`)만 읽는다(drift inventory 2026-09-28). 그래서 필드마다 상태를 박는다:
    선언할 수 있다는 이유로 **실행된 것처럼 보이면 안 된다.**
    """

    EXECUTABLE_VIA_RECIPE = "executable_via_recipe"
    # 실행되는 축이다. **실행 정본은 `ResolvedRecipe`**(recipe JSON) — 여기 값은 안 읽힌다
    DECLARED_BUT_NOT_WIRED = "declared_but_not_wired"
    # 🔴 **실행하는 주체가 아직 없다.** 선언해도 아무 일도 안 일어난다
    UNSUPPORTED = "unsupported"
    # 선언 자체가 지금 계약과 맞지 않는다 — 쓰지 않는다


#: 필드 경로 → (상태, 어디서 실행되나 / 왜 안 되나). **전 필드가 여기 있어야 한다** —
#: `test_spec_contract.py` 가 모델 필드와 대조한다. 필드가 늘면 여기가 먼저 깨진다
FIELD_STATUS: dict[str, tuple[FieldStatus, str]] = {
    "experiment_id": (FieldStatus.EXECUTABLE_VIA_RECIPE, "메타 — recipe_id 가 대응"),
    "created": (FieldStatus.EXECUTABLE_VIA_RECIPE, "메타"),
    "question": (FieldStatus.EXECUTABLE_VIA_RECIPE, "메타 — 스윕 YAML question"),
    "hypothesis": (FieldStatus.DECLARED_BUT_NOT_WIRED, "기록 전용 — 실행과 무관"),
    "baseline": (FieldStatus.DECLARED_BUT_NOT_WIRED, "기록 전용 — regress 는 runs/baseline.json 을 읽는다"),
    "corpus": (FieldStatus.DECLARED_BUT_NOT_WIRED, "코퍼스는 _corpus.documents()·스냅샷이 정한다"),
    "seed": (FieldStatus.DECLARED_BUT_NOT_WIRED, "난수를 쓰는 실행 경로가 없다"),
    "parsers": (FieldStatus.DECLARED_BUT_NOT_WIRED,
                "이 YAML 의 lanes[*].chain 을 읽는 코드는 0 — chain·fallback 실행은 `./run.sh parse --chain` "
                "(CLI 층, P0-4a) 이 한다. ▲ selection·fusion 은 미배선이고 `build_document` 가 둘 이상이면 선다 (P0-4b)"),
    "normalizer": (FieldStatus.DECLARED_BUT_NOT_WIRED, "정규화 규칙 목록을 실행이 안 읽는다"),
    "chunker": (FieldStatus.EXECUTABLE_VIA_RECIPE,
                "실행 값은 recipe `chunking` 블록 + config table_chunker·repeat_header. "
                "▲ lane 별 id·topology·section_source 는 미배선 (P0-3·P0-6)"),
    "refiner": (FieldStatus.DECLARED_BUT_NOT_WIRED, "파이프라인이 정제를 안 부른다 (refine_probe 만)"),
    "embedding": (FieldStatus.EXECUTABLE_VIA_RECIPE,
                  "recipe `embedding`·`index`·config embed_model. ▲ input_source 는 **축이 아니다** — "
                  "IndexCandidate 가 정한다(P0-1). batch_size 는 runtime"),
    "index": (FieldStatus.EXECUTABLE_VIA_RECIPE,
              "recipe `index_run`·`index`. ▲ dense/sparse store·filterable 은 미배선"),
    "retriever": (FieldStatus.EXECUTABLE_VIA_RECIPE,
                  "recipe config retriever·candidate_k·top_k. ▲ dense_k·sparse_k·fusion·version_policy 는 "
                  "미배선 — hybrid 는 candidate_k 를 쓰고 RRF k 는 부품 상수다"),
    "reranker": (FieldStatus.EXECUTABLE_VIA_RECIPE, "recipe config reranker"),
    "generator": (FieldStatus.EXECUTABLE_VIA_RECIPE, "recipe `generation`·config generator_model"),
    "evaluation": (FieldStatus.DECLARED_BUT_NOT_WIRED, "채점 설정은 러너 호출 인자(골든셋·pass@)다"),
}
