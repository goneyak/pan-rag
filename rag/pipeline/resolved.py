"""`ResolvedRecipe` — **런이 실제로 쓴 구성의 유일한 정본** (P0-2).

🔴 **왜 생겼나 — `[drift inventory 2026-09-28]`** (`knowledge/resolved-recipe-drift.md`).
설정이 **여섯 군데**에서 들어왔다 — `ExperimentSpec` · `PipelineSpec` · CLI 기본값 · 환경변수 ·
recipe JSON · 스윕 YAML. 채택 recipe(`mgmt-slides-v1`)는 **실행에 안 쓰였고**, R4 를 재현하려면
환경변수 넷 + 인자 넷을 사람이 맞춰야 했다. `answer_run` 의 CLI 기본값(hybrid·리랭커·soft)은
recipe 와 셋이 달라 **인자를 하나 빠뜨리면 R4 가 아닌 것을 R4 라고 쟀다.**

## 구조

    recipe JSON  +  명시 override  +  runtime 값
                 ↓ resolve()
           ResolvedRecipe   ← 불변. 러너는 이것만 받는다
                 ↓
               러너

- `PipelineSpec` = 실행 가능한 축의 **스키마(뼈대)**. 값의 정본이 아니다
- `ResolvedRecipe` = 모든 값이 채워진 **최종 스냅샷**. 런 산출물에 통째로 실린다

## 우선순위 — 두 층뿐이다

    ① recipe `config`   ② 사용자가 **명시한** override

🔴 **세 번째 층(코드 기본값)이 없다.** recipe 가 축 하나라도 빠뜨리면 `PipelineSpec` 기본값으로
채우지 않고 **선다** — 채우는 순간 "선언하지 않은 값으로 돌았다" 가 다시 생긴다.
CLI 인자는 `default=None` 이어야 하고, `None` 은 "안 줬다" 로 읽어 override 에 넣지 않는다.

`runtime` 은 **알고리즘이 아닌 값**(출력 경로·골든셋 경로·프로필 등)이다. 기록은 하되
`resolved_hash` 에는 안 넣는다 — 넣으면 같은 구성이 기계마다 다른 해시가 된다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, Field

from rag.paths import PROJECT_ROOT
from rag.indexes.population import POPULATION_POLICY, LEXICAL_POPULATION, POPULATION_POLICIES
from rag.pipeline.spec import PipelineSpec
from rag.schema.document import StrictModel

RECIPES_DIR = PROJECT_ROOT / "recipes"

#: `PipelineSpec` 밖에 있지만 **실행 정체성**인 축. override 로 바꿀 수 있다.
#: ▲ `index_run` 은 색인 **접두어**다(`index/{run}-{문서}`). 디렉터리 이름이 아니다
EXTRA_AXES = ("index_run", "population_policy")

#: 🔴 **생성 층 축** — `retrieval_hash` 에서 뺀다 (2c). 생성 설정만 다른 두 구성의 검색 부분이
#: 같은지를 생성 설정과 섞지 않고 답하기 위해서다
GENERATION_PIPELINE_FIELDS = ("generator_model", "context_k", "max_context_chars")

#: 🔴 **실행 모드 필드 — recipe 축이 아니다** (2c 정정). `generate` 는 *이 러너가 생성까지
#: 하나* 이지 구성이 아니다. recipe 에 쓰면 선다, override 로도 못 준다. 러너가
#: `pipeline_for(mode)` 로 받는다 → 세 러너의 `resolved_hash` 가 **같다**
MODE_FIELDS = ("generate",)
#: 모드 → 생성 여부. 모드는 런 산출물의 runtime 에 남긴다
RUN_MODES = {"eval": False, "pipe_check": False, "exp": False, "answer": True,
             "embed": False, "query": False, "diag": False, "guard": False, "probe": False}

#: 🔴 **계약 판** — 해시에 들어간다. `[2026-09-28]` v1 은 임베딩·색인·청커 축 일부를 **안 담았다**
#: (그 값들은 코드에 박혀 있었다). v2 부터 실제 실행 축을 전부 담는다. ⇒ 같은 R4 구성이어도
#: v1 해시(`ce2aec…`)와 v2 해시는 **달라야 맞다** — 빠져 있던 축이 들어왔기 때문이다
CONTRACT_VERSION = 2   # ▲ P-071(후보 풀 값 4개 명시)에서 올리지 않았다 — build() 에도 들어 색인 build_hash 대조가 전부 깨진다. 값은 pipeline 에 들어 resolved/retrieval 해시는 이미 바뀐다

#: 🔴 **임베딩 입력 원천은 설정 축이 아니다** (P0-1 · 2e 결정). 입력은 `IndexCandidate.content` 가
#: 정하고, `content_raw` 를 임베딩하려면 **표현을 하나 더 만든다.** 색인 행(`EmbeddingResult`)과
#: 호환 검사(`check_compatible`)가 이 값을 **기록 필드**로 읽으므로 상수로 한 곳에만 둔다
EMBED_INPUT_SOURCE = "content"


class GenerationSpec(StrictModel):
    """생성기 설정 (P0-2 2c). **모델·context 예산은 여기 없다** — `PipelineSpec` 에 이미 있다.

    전엔 `temperature 0.0 · max_tokens 600` 이 `databricks_chat.py` 생성자 기본값이었고
    CLI 로도 안 열려 있어 **런 산출물 어디에도 안 남았다.** 기본값이 바뀌면 같은 recipe 가
    다른 답을 냈을 것이다. `timeout` 은 여기 없다 — 결과가 아니라 기다림을 바꾼다(runtime).
    """

    generator: str = Field(min_length=1)       # registry 이름. 예: databricks_chat
    prompt: str = Field(min_length=1)
    # "builtin" = 생성기 내장 템플릿(`prompts.BUILTIN_ID`) · 그 외 = 판본 파일 경로(D-045)
    prompt_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    # 🔴 **recipe 가 선언하고 resolver 가 대조한다** — 이름(`v3`)만으로는 본문이 id 그대로
    # 바뀐 것을 못 잡는다. 다르면 선다 (`PromptTemplate.digest()`)
    temperature: float = Field(ge=0.0)
    max_tokens: int = Field(ge=1)


class ChunkingConfig(StrictModel):
    """🔴 **지금 실행 중인 청커 값** (2e). 전엔 `rag/chunkers/build.py` 에 숫자로 박혀 있었다.

    청커를 **재설계하지 않는다** — 있는 손잡이만 드러낸다(레인 규칙·전략 분류는 P0-3·P0-6).
    `table_chunker`·`repeat_header` 는 여기 없다 — `PipelineSpec` 에 이미 있고 `label()`·
    `regress` 가 거기서 읽는다. 정본을 둘로 만들지 않는다.
    """

    structure_threshold: float = Field(gt=0.0, le=1.0)   # StructureResolver 매칭 임계
    prose_target_tokens: int = Field(ge=1)               # FlowChunker
    prose_min_tokens: int = Field(ge=0)
    block_max_chars: int = Field(ge=1)                   # BlockChunker (표·그림)
    record_min_cells: int = Field(ge=1)                  # RecordChunker (표 행)


class EmbedConfig(StrictModel):
    """**임베딩할 문자열과 벡터**를 바꾸는 값. 모델 이름은 `PipelineSpec.embed_model` 이다.

    전엔 `CONFIG` 리터럴이 **세 벌**(wiring · eval_run · pipeline/runner)에 있었다.
    """

    document_prefix: str          # 🔴 빈 문자열도 **선언**이다 — "안 붙이기로 정했다"
    query_prefix: str
    normalization: str = Field(min_length=1)       # 예: model_native (다시 정규화하지 않는다)
    representations: list[str] = Field(min_length=1)   # dense | sparse — 색인이 무엇을 담나


class IndexConfig(StrictModel):
    """벡터를 **어떻게 비교하고** backend 가 **무엇을 받나.** `index_run`(어느 색인)은 최상위다."""

    metric: str = Field(min_length=1)              # cosine | dot | l2
    max_chars: int = Field(ge=1)
    # 🔴 **backend 수용 한도** (P-061) — 적격성이 아니다. 전엔 `embed_run.EMBED_MAX_CHARS`


class PlannerSpec(StrictModel):
    """P0-8b — capability gate 의 **활성 정책** (P-067 ⑧). 규칙이 하나라도 켜지면 질의 결과를 바꾸는
    알고리즘 설정이므로 recipe 가 선언하고 해시에 든다. 코퍼스 yaml 을 planner 가 따로 읽는 경로는 없다 —
    P0-2 에서 없앤 두 번째 설정 통로다.

    `policy_digest` 는 규칙 파일 **내용** 해시 — 파일이 바뀌면 선언과 달라 선다(프롬프트 digest 와 같은 규율).
    """

    policy_id: str = Field(min_length=1)
    policy: str = Field(min_length=1)          # 규칙 파일 경로(루트 기준). `capability_rules:` 목록
    policy_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


#: recipe 최상위 블록 → 스키마. **생성·planner 층은 선택이다** — 검색 러너는 생성 없이 돈다,
#: planner 는 활성 정책이 있을 때만 선언한다(없으면 규칙 0 = 지금 동작)
REQUIRED_BLOCKS: dict[str, type[StrictModel]] = {
    "chunking": ChunkingConfig, "embedding": EmbedConfig, "index": IndexConfig}
OPTIONAL_BLOCKS: dict[str, type[StrictModel]] = {"generation": GenerationSpec, "planner": PlannerSpec}
BLOCKS = {**REQUIRED_BLOCKS, **OPTIONAL_BLOCKS}
#: 하위호환 이름 — 2c 코드가 쓴다
GEN_PREFIX = "generation."


def _resolve_root() -> Path:
    from rag.paths import PROJECT_ROOT
    return PROJECT_ROOT


class RecipeResolutionError(ValueError):
    """🔴 **모르면 고르지 않고 선다.** 해석 실패는 전부 이것으로 터진다."""


class ResolvedRecipe(StrictModel):
    """한 런의 최종 구성. **생성 후 못 바꾼다** — 바꾸려면 다시 `resolve()` 한다."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe_id: str
    recipe_sha256: str                 # recipe 파일 **내용** 해시 — 파일이 바뀌면 달라진다
    contract_version: int = CONTRACT_VERSION
    index_run: str = Field(min_length=1)
    pipeline: PipelineSpec
    chunking: ChunkingConfig
    embedding: EmbedConfig
    index: IndexConfig
    generation: GenerationSpec | None = None
    # `None` = recipe 가 생성 층을 선언하지 않았다. 생성 러너는 이걸 요구하고 **선다**
    planner: PlannerSpec | None = None
    # `None` = 활성 planner 정책 없음 = 규칙 0 (P0-8a 동작). 🔴 None 이면 **해시에 안 든다** — 옛 런과 같은 구성이다
    population_policy: str = POPULATION_POLICY
    filter_config_digest: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    # 🔴 recipe 와 **다르게** 돈 축. 비어 있으면 recipe 그대로다 — 인수조건 9 가 여길 본다
    runtime: dict[str, Any] = Field(default_factory=dict)

    # ── 정체성 ──────────────────────────────────────────────────────────
    def _blocks(self, *names: str) -> dict[str, Any]:
        return {n: (getattr(self, n).model_dump() if getattr(self, n) is not None else None)
                for n in names}

    def legacy_algorithmic(self) -> dict[str, Any]:
        """해시에 들어가는 것 — **실행 결과를 바꾸는 값만.** recipe_id·runtime 은 뺀다.

        recipe_id 를 빼는 이유: 이름이 다른 두 recipe 가 같은 구성이면 **같은 런**이다.
        "같은 구성으로 돌렸나" 를 이름이 아니라 값으로 답하게 한다.
        """
        pipe = {k: v for k, v in self.pipeline.model_dump().items() if k not in MODE_FIELDS}
        blocks = self._blocks(*BLOCKS)
        if blocks.get("planner") is None:
            # 🔴 planner 없음 = 규칙 0 = 동작 동일. 키를 넣으면 P0-8b 전 모든 런의 resolved_hash 가 바뀐다 —
            # 그건 구성 변화가 아니라 스키마 변화다. 정책이 **있을 때만** 해시에 든다(P-067 ⑧)
            blocks.pop("planner", None)
        return {"contract_version": self.contract_version, "index_run": self.index_run,
                "pipeline": pipe, **blocks}

    def algorithmic(self) -> dict[str, Any]:
        identity = self.legacy_algorithmic()
        if self.filter_config_digest is not None:
            identity.update(identity_scheme="policy-content-v1",
                            filter_config_digest=self.filter_config_digest)
        if self.population_policy != POPULATION_POLICY:
            identity["population_policy"] = self.population_policy
        return identity

    @property
    def legacy_resolved_hash(self) -> str:
        return self._hash(self.legacy_algorithmic())

    def retrieval(self) -> dict[str, Any]:
        """**검색 구성만** — 색인·청킹·임베딩 + 질의·검색·후처리 축. 생성 층은 뺀다."""
        pipe = {k: v for k, v in self.pipeline.model_dump().items()
                if k not in GENERATION_PIPELINE_FIELDS + MODE_FIELDS}
        identity = {"contract_version": self.contract_version, "index_run": self.index_run,
                    "pipeline": pipe, **self._blocks(*REQUIRED_BLOCKS)}
        if self.planner is not None or self.filter_config_digest is not None:
            identity.update(identity_scheme="policy-content-v1")
            if self.planner is not None:
                identity["planner"] = self.planner.model_dump()
            if self.filter_config_digest is not None:
                identity["filter_config_digest"] = self.filter_config_digest
        if self.population_policy != POPULATION_POLICY:
            identity["population_policy"] = self.population_policy
        return identity

    @staticmethod
    def _hash(obj: dict[str, Any]) -> str:
        canon = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def build(self) -> dict[str, Any]:
        """**색인을 만든 구성** — 벡터와 청크 본문을 바꾸는 축만 (2e).

        `index_run`(이름)은 뺀다 — 같은 구성을 새 접두어로 다시 빌드하면 **같은 build_hash** 여야
        대조가 된다. `query_prefix`·`metric` 도 뺀다 — 질의·비교 쪽이지 색인 내용이 아니다.
        """
        p = self.pipeline
        emb = self.embedding.model_dump()
        emb.pop("query_prefix")
        return {"contract_version": self.contract_version, "embed_model": p.embed_model,
                "table_chunker": p.table_chunker, "repeat_header": p.repeat_header,
                "chunking": self.chunking.model_dump(), "embedding": emb,
                "max_chars": self.index.max_chars}

    @property
    def build_hash(self) -> str:
        return self._hash(self.build())

    @property
    def resolved_hash(self) -> str:
        return self._hash(self.algorithmic())

    @property
    def retrieval_hash(self) -> str:
        return self._hash(self.retrieval())

    def label(self) -> str:
        return self.pipeline.label()

    # ── 실행 쪽이 받는 모양 — **러너가 값을 조립하지 않게** 여기서 만든다 ──────────
    def pipeline_for(self, mode: str) -> PipelineSpec:
        """러너가 실행할 스펙 — **모드만** 채운다. 구성은 그대로다."""
        if mode not in RUN_MODES:
            raise RecipeResolutionError(f"모르는 실행 모드 {mode} — {sorted(RUN_MODES)}")
        if self.population_policy == LEXICAL_POPULATION and mode not in ("query", "eval"):
            raise RecipeResolutionError(f"lexical population is not supported by {mode}")
        spec = self.pipeline.model_copy(update={"generate": RUN_MODES[mode]})
        spec._filter_config_digest = self.filter_config_digest
        return spec

    def chunk_args(self) -> dict[str, Any]:
        """`build_chunks()` 키워드 인자 전부. 청커 축의 **유일한** 출처다."""
        return {"table_chunker": self.pipeline.table_chunker,
                "repeat_header": self.pipeline.repeat_header == "on",
                **self.chunking.model_dump()}

    def search_config(self) -> dict[str, Any]:
        """질의 임베딩·검색에 넘기는 설정. 전엔 `CONFIG` 리터럴 세 벌이었다."""
        cfg = {"input_source": EMBED_INPUT_SOURCE,
               "document_prefix": self.embedding.document_prefix,
               "query_prefix": self.embedding.query_prefix,
               "metric": self.index.metric}
        # Preserve the historical default; nondefault normalization must reach the query adapter.
        if self.embedding.normalization != "model_native":
            cfg["normalization"] = self.embedding.normalization
        return cfg

    def embed_config(self, *, batch_size: int) -> dict[str, Any]:
        """색인 빌드의 임베더 설정. `batch_size` 는 **runtime** — 벡터를 안 바꾼다."""
        return {"input_source": EMBED_INPUT_SOURCE,
                "document_prefix": self.embedding.document_prefix,
                "query_prefix": self.embedding.query_prefix,
                "normalization": self.embedding.normalization,
                "representations": list(self.embedding.representations),
                "batch_size": batch_size}

    def prompt_template(self):
        """생성 러너가 쓸 템플릿. **resolve 때 대조한 digest 를 다시 대조한다** —
        그 사이 파일이 바뀌었으면 선다."""
        if self.generation is None:
            raise RecipeResolutionError(f"{self.recipe_id}: generation 층이 없다")
        t = load_prompt(self.generation.prompt)
        if t.digest() != self.generation.prompt_digest:
            raise RecipeResolutionError(
                f"{self.recipe_id}: 프롬프트 {self.generation.prompt} 가 resolve 뒤에 바뀌었다")
        return t

    def to_artifact(self) -> dict[str, Any]:
        """런 산출물에 싣는 모양. **이 dict 하나로 런을 다시 만들 수 있어야 한다.**"""
        return {
            "resolved_contract_version": self.contract_version,
            "identity_scheme": "policy-content-v1" if (self.planner is not None or self.filter_config_digest is not None) else "legacy-v2",
            "filter_config_digest": self.filter_config_digest,
            "population_policy": self.population_policy,
            "legacy_resolved_hash": self.legacy_resolved_hash,
            "recipe_id": self.recipe_id,
            "recipe_sha256": self.recipe_sha256,
            "resolved_hash": self.resolved_hash,
            "retrieval_hash": self.retrieval_hash,
            "build_hash": self.build_hash,
            "index_run": self.index_run,
            "pipeline": self.pipeline.as_dict(),
            **self._blocks(*BLOCKS),
            "overrides": dict(self.overrides),
            "runtime": dict(self.runtime),
        }


# ── 해석 ────────────────────────────────────────────────────────────────
def recipe_path(ref: str | Path) -> Path:
    """id(`mgmt-slides-v1`) 또는 경로 → 파일. 없으면 선다."""
    p = Path(ref)
    if p.suffix != ".json":
        p = RECIPES_DIR / f"{ref}.json"
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    if not p.is_file():
        raise RecipeResolutionError(f"recipe 가 없다 — {ref} (찾은 자리: {p})")
    return p


def load_recipe(ref: str | Path) -> tuple[dict[str, Any], str]:
    """recipe 원본 dict 와 내용 해시."""
    raw = recipe_path(ref).read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _pipeline_fields() -> set[str]:
    """recipe 가 선언하는 축 — **모드 필드는 뺀다.**"""
    return set(PipelineSpec.model_fields) - set(MODE_FIELDS)


def load_prompt(ref: str):
    """`builtin` 또는 판본 파일 경로(상대면 프로젝트 루트 기준) → `PromptTemplate`."""
    from rag.generators.prompts import PromptTemplate
    if ref == "builtin":
        return PromptTemplate.builtin()
    p = Path(ref)
    return PromptTemplate.load(p if p.is_absolute() else PROJECT_ROOT / p)


def _split_block_overrides(given: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """`chunking.block_max_chars` 같은 키를 블록별로 가른다."""
    out: dict[str, dict[str, Any]] = {b: {} for b in BLOCKS}
    for k, v in given.items():
        b, dot, f = k.partition(".")
        if dot and b in BLOCKS:
            out[b][f] = v
    return out


def resolve(recipe: dict[str, Any] | str | Path, *,
            overrides: dict[str, Any] | None = None,
            runtime: dict[str, Any] | None = None,
            recipe_sha256: str | None = None) -> ResolvedRecipe:
    """recipe + 명시 override → `ResolvedRecipe`. **실패는 전부 선다.**

    `overrides` 의 값이 `None` 이면 **안 준 것**으로 본다(CLI `default=None` 과 짝).
    블록 축은 `<블록>.<필드>` 로 준다 — `chunking.block_max_chars` · `generation.prompt`.
    """
    if not isinstance(recipe, dict):
        recipe, recipe_sha256 = load_recipe(recipe)
    if recipe_sha256 is None:
        # dict 로 받았으면 그 dict 의 정규형으로 해시한다 — 테스트·스윕이 이 길로 온다
        recipe_sha256 = hashlib.sha256(json.dumps(
            recipe, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    rid = recipe.get("recipe_id")
    if not rid:
        raise RecipeResolutionError("recipe_id 가 없다")

    config = recipe.get("config")
    if not isinstance(config, dict):
        raise RecipeResolutionError(f"{rid}: `config` 가 없다")

    fields = _pipeline_fields()
    mode_in = sorted(set(config) & set(MODE_FIELDS))
    if mode_in:
        raise RecipeResolutionError(
            f"{rid}: config 에 실행 모드 {mode_in} 가 있다 — recipe 축이 아니다. "
            f"러너가 정한다(`pipeline_for(mode)`). recipe 에서 지운다")
    # ① 모르는 축 — 오타·옛 이름이 조용히 무시되면 "바꿨는데 안 변한다" 가 된다
    unknown = sorted(set(config) - fields)
    if unknown:
        raise RecipeResolutionError(f"{rid}: config 에 모르는 축 {unknown}")
    # ② 빠진 축 — 🔴 **코드 기본값으로 채우지 않는다.** 이게 P0-2 의 요점이다
    missing = sorted(fields - set(config))
    if missing:
        raise RecipeResolutionError(
            f"{rid}: config 가 축 {missing} 를 선언하지 않았다 — "
            f"`PipelineSpec` 기본값으로 채우지 않는다. recipe 에 명시한다")

    index_run = recipe.get("index_run")
    if not index_run:
        raise RecipeResolutionError(f"{rid}: `index_run` 이 없다 — 어느 색인을 읽을지 모른다")

    raw_blocks: dict[str, dict[str, Any] | None] = {}
    for b in BLOCKS:
        v = recipe.get(b)
        if v is not None and not isinstance(v, dict):
            raise RecipeResolutionError(f"{rid}: `{b}` 가 매핑이 아니다")
        if v is None and b in REQUIRED_BLOCKS:
            raise RecipeResolutionError(
                f"{rid}: `{b}` 블록이 없다 — 계약 v{CONTRACT_VERSION} 은 실행 축을 전부 선언한다. "
                f"코드에 박힌 값으로 채우지 않는다")
        raw_blocks[b] = v

    # ③ override — None 은 "안 줬다". 모르는 키는 선다 (스윕·CLI 공통)
    given = {k: v for k, v in (overrides or {}).items() if v is not None}
    by_block = _split_block_overrides(given)
    bad = sorted(k for k in given if "." not in k and k not in fields and k not in EXTRA_AXES)
    # 모드 필드는 override 로도 못 준다 — 구성이 아니라서 hash 에 들어가지 않는다
    bad += sorted(k for k in given if k in MODE_FIELDS)
    bad += sorted(k for k in given if "." in k and k.partition(".")[0] not in BLOCKS)
    for b, fs in by_block.items():
        bad += sorted(f"{b}.{f}" for f in set(fs) - set(BLOCKS[b].model_fields))
    if bad:
        raise RecipeResolutionError(f"{rid}: override 에 모르는 축 {bad}")
    for b in OPTIONAL_BLOCKS:
        if by_block[b] and raw_blocks[b] is None:
            raise RecipeResolutionError(
                f"{rid}: recipe 에 `{b}` 가 없는데 override {sorted(by_block[b])} 를 줬다 — "
                f"없는 층의 일부만 채우지 않는다. recipe 에 그 층을 선언한다")

    merged = {**config, **{k: v for k, v in given.items() if k in fields}}
    index_run = given.get("index_run", index_run)
    try:
        pipeline = PipelineSpec(**merged)
    except ValueError as e:                       # pydantic ValidationError 포함
        raise RecipeResolutionError(f"{rid}: 구성이 스키마를 못 넘었다 — {e}") from e
    pipeline.assert_order_valid()
    population = given.get("population_policy", recipe.get("population_policy", POPULATION_POLICY))
    if population not in POPULATION_POLICIES:
        raise RecipeResolutionError(f"unknown population policy: {population}")
    if population == LEXICAL_POPULATION and (
            pipeline.retriever != "bm25" or pipeline.reranker != "none" or pipeline.mmr):
        raise RecipeResolutionError("lexical population requires bm25, no reranker and no MMR")

    built: dict[str, Any] = {}
    for b, schema in BLOCKS.items():
        raw = raw_blocks[b]
        if raw is None:
            built[b] = None
            continue
        missing_b = sorted(set(schema.model_fields) - set(raw))
        if missing_b:
            raise RecipeResolutionError(f"{rid}: {b} 가 {missing_b} 를 선언하지 않았다")
        merged_b = {**raw, **by_block[b]}
        if b == "planner":
            # 🔴 규칙 파일 digest 대조 — 선언 ≠ 실제 면 선다. 규칙이 바뀌었는데 hash 가 그대로인 런을 막는다
            pth = _resolve_root() / merged_b["policy"]
            try:
                actual = "sha256:" + hashlib.sha256(pth.read_bytes()).hexdigest()
            except OSError as e:
                raise RecipeResolutionError(f"{rid}: planner 정책 {merged_b['policy']} 를 못 읽었다 — {e}") from e
            if merged_b.get("policy_digest") != actual:
                raise RecipeResolutionError(
                    f"{rid}: planner 정책 {merged_b['policy']} 본문이 선언과 다르다 — "
                    f"선언 {merged_b.get('policy_digest')} ≠ 실제 {actual}. 규칙을 바꿨으면 digest 도 갱신한다")
        if b == "generation":
            # 🔴 프롬프트 digest 대조. **프롬프트를 override 했고 digest 는 안 줬으면** 실제 값을
            # 채운다(바뀐 사실은 overrides 에 남는다). 그 외엔 선언값 ≠ 실제값 이면 선다
            try:
                actual = load_prompt(merged_b["prompt"]).digest()
            except (OSError, ValueError) as e:
                raise RecipeResolutionError(
                    f"{rid}: 프롬프트 {merged_b['prompt']} 를 못 읽었다 — {e}") from e
            gg = by_block[b]
            if "prompt" in gg and "prompt_digest" not in gg:
                merged_b["prompt_digest"] = actual
                given = {**given, GEN_PREFIX + "prompt_digest": actual}
            elif merged_b.get("prompt_digest") != actual:
                raise RecipeResolutionError(
                    f"{rid}: 프롬프트 {merged_b['prompt']} 본문이 선언과 다르다 — "
                    f"선언 {merged_b.get('prompt_digest')} ≠ 실제 {actual}. "
                    f"본문을 바꿨으면 판본 id 를 올리고 recipe 의 prompt_digest 를 갱신한다")
        try:
            built[b] = schema(**merged_b)
        except ValueError as e:
            raise RecipeResolutionError(f"{rid}: {b} 가 스키마를 못 넘었다 — {e}") from e

    # ④ recipe 가 적어둔 label 과 실제 구성이 다르면 — recipe 안에서 이미 drift 다
    declared_label = recipe.get("label")
    if declared_label and not given:
        actual_label = pipeline.label()
        if actual_label != declared_label:
            raise RecipeResolutionError(
                f"{rid}: recipe 의 label '{declared_label}' ↔ config 가 만드는 label '{actual_label}'")

    # 🔴 **recipe 와 값이 같은 override 는 지운다** — "바꾼 축" 만 남아야 diff 가 읽힌다
    base = {**config, "index_run": recipe["index_run"],
            "population_policy": recipe.get("population_policy", POPULATION_POLICY),
            **{f"{b}.{k}": v for b, raw in raw_blocks.items() for k, v in (raw or {}).items()}}
    changed = {k: v for k, v in given.items() if base.get(k) != v}

    filter_path = _resolve_root() / pipeline.filter_config
    try:
        filter_digest = "sha256:" + hashlib.sha256(filter_path.read_bytes()).hexdigest()
    except FileNotFoundError:
        # Offline historical recipe inspection remains possible; actual consumers fail if missing.
        filter_digest = None
    except OSError as exc:
        raise RecipeResolutionError(f"{rid}: cannot read filter configuration: {exc}") from exc

    return ResolvedRecipe(recipe_id=rid, recipe_sha256=recipe_sha256, index_run=index_run,
                          pipeline=pipeline, filter_config_digest=filter_digest, population_policy=population,
                          overrides=changed, runtime=dict(runtime or {}),
                          **built)
