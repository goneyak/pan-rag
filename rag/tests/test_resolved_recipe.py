"""`ResolvedRecipe` 계약 (P0-2 Phase 2a).

🔴 **이 파일이 지키는 것 — 선언한 값과 실행한 값이 갈라지지 않는다.**
drift inventory(`knowledge/resolved-recipe-drift.md`)가 찾은 사고 형태를 하나씩 막는다:
빠진 축을 코드 기본값으로 채우기 · 모르는 키 조용히 무시 · 환경변수가 구성을 바꾸기.
"""
from __future__ import annotations

import copy
import json

import pytest

from rag.paths import PROJECT_ROOT
from rag.pipeline.resolved import (ChunkingConfig, EmbedConfig, GenerationSpec, IndexConfig,
                                   RecipeResolutionError, ResolvedRecipe, load_recipe,
                                   resolve)
from rag.pipeline.spec import PipelineSpec

ADOPTED = "mgmt-slides-v1"
# 채택 recipe 를 **그 recipe 로 잰** 런. 배포본엔 `runs/` 가 없다 → 그땐 skip 이 정상
R4_RUN_SPEC = PROJECT_ROOT / "runs" / "runs.eval.R4.approved.jsonl.spec.json"


def _recipe() -> dict:
    return copy.deepcopy(load_recipe(ADOPTED)[0])


# ── 채택 recipe 가 **환경변수 없이** 풀린다 ─────────────────────────────
def test_adopted_recipe_resolves_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("RAGKIT_EMBED_MODEL", "RAGKIT_INDEX_RUN",
              "RAGKIT_TABLE_CHUNKER", "RAGKIT_REPEAT_HEADER"):
        monkeypatch.delenv(k, raising=False)
    r = resolve(ADOPTED)
    assert r.index_run == "R4"
    assert r.pipeline.table_chunker == "both" and r.pipeline.repeat_header == "on"
    assert r.pipeline.retriever == "dense" and r.pipeline.reranker == "none"
    assert r.overrides == {}


def test_env_cannot_change_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """🔴 인수조건 6 — 환경변수가 알고리즘 축을 못 바꾼다."""
    h = resolve(ADOPTED).resolved_hash
    monkeypatch.setenv("RAGKIT_INDEX_RUN", "R2")
    monkeypatch.setenv("RAGKIT_TABLE_CHUNKER", "block")
    monkeypatch.setenv("RAGKIT_EMBED_MODEL", "qwen3-embedding:0.6b")
    assert resolve(ADOPTED).resolved_hash == h


@pytest.mark.skipif(not R4_RUN_SPEC.exists(), reason="runs/ 없음 (배포본)")
def test_adopted_recipe_equals_recorded_r4_run() -> None:
    """🔴 인수조건 7 의 계약 쪽 — recipe 만으로 푼 구성 = R4 런이 **실제로 기록한** 구성."""
    recorded = json.loads(R4_RUN_SPEC.read_text(encoding="utf-8"))
    recorded = {k: v for k, v in recorded.items() if not k.startswith("_")}
    now = resolve(ADOPTED).pipeline.model_dump()
    # P-071(2026-09-29): 후보 풀 값 4개가 새로 명시됐다. R4 런 기록에는 없지만 **그때 실제로 돈 값**(생성자 기본값)과 같아야 한다
    added = {"rrf_k": 60, "dedup_overfetch": 2, "filter_overfetch": 20, "lane_overfetch": 20}
    assert {k: v for k, v in now.items() if k not in added} == recorded
    assert {k: now[k] for k in added} == added


# ── 빠진 축 · 모르는 축 — 조용히 넘어가지 않는다 ──────────────────────
def test_missing_axis_is_not_filled_from_code_default() -> None:
    d = _recipe()
    del d["config"]["reranker"]           # PipelineSpec 기본값 "none" 과 같아도 선다
    with pytest.raises(RecipeResolutionError, match="reranker"):
        resolve(d)


def test_unknown_config_key_fails() -> None:
    d = _recipe()
    d["config"]["rerankr"] = "none"
    with pytest.raises(RecipeResolutionError, match="rerankr"):
        resolve(d)


def test_unknown_override_fails() -> None:
    """🔴 인수조건 5 — 스윕·CLI 의 모르는 키는 버려지지 않고 선다."""
    with pytest.raises(RecipeResolutionError, match="mmr_lamda"):
        resolve(ADOPTED, overrides={"mmr_lamda": 0.5})


def test_missing_index_run_fails() -> None:
    d = _recipe()
    d.pop("index_run")
    with pytest.raises(RecipeResolutionError, match="index_run"):
        resolve(d)


def test_label_drift_inside_recipe_fails() -> None:
    d = _recipe()
    d["label"] = "hybrid+rr"
    with pytest.raises(RecipeResolutionError, match="label"):
        resolve(d)


# ── override · 해시 ────────────────────────────────────────────────────
def test_none_override_means_not_given() -> None:
    """CLI `default=None` 과 짝 — 안 준 인자가 recipe 를 덮지 않는다."""
    r = resolve(ADOPTED, overrides={"top_k": None, "reranker": None})
    assert r.pipeline.top_k == 10 and r.overrides == {}


def test_override_applies_and_is_recorded() -> None:
    r = resolve(ADOPTED, overrides={"top_k": 20})
    assert r.pipeline.top_k == 20
    assert r.overrides == {"top_k": 20}           # 인수조건 9 — 다르게 돈 축이 보인다


def test_override_equal_to_recipe_is_not_recorded_as_change() -> None:
    assert resolve(ADOPTED, overrides={"top_k": 10}).overrides == {}


def test_index_run_override() -> None:
    r = resolve(ADOPTED, overrides={"index_run": "R4-p0p1b"})
    assert r.index_run == "R4-p0p1b" and r.overrides == {"index_run": "R4-p0p1b"}


def test_hash_is_deterministic_and_value_based() -> None:
    """🔴 인수조건 4 — 같은 recipe + 같은 override → 같은 해시. 다르면 다르다."""
    a = resolve(ADOPTED, overrides={"top_k": 20})
    b = resolve(ADOPTED, overrides={"top_k": 20})
    assert a.resolved_hash == b.resolved_hash
    assert resolve(ADOPTED).resolved_hash != a.resolved_hash


def test_runtime_does_not_change_hash() -> None:
    """runtime(경로·프로필)은 기록하되 정체성에 안 넣는다 — 기계마다 해시가 갈리면 안 된다."""
    a = resolve(ADOPTED, runtime={"out": "/tmp/a.jsonl"})
    b = resolve(ADOPTED, runtime={"out": "/elsewhere/b.jsonl"})
    assert a.resolved_hash == b.resolved_hash
    assert a.runtime != b.runtime


def test_recipe_id_is_not_part_of_hash() -> None:
    d = _recipe()
    d["recipe_id"] = "same-config-other-name"
    assert resolve(d).resolved_hash == resolve(ADOPTED).resolved_hash


def test_resolved_recipe_is_frozen() -> None:
    r = resolve(ADOPTED)
    with pytest.raises(Exception):
        r.index_run = "R2"                         # type: ignore[misc]


def test_artifact_round_trip() -> None:
    """🔴 인수조건 3 — 산출물 dict 하나로 같은 구성을 다시 만든다."""
    r = resolve(ADOPTED, overrides={"top_k": 20}, runtime={"out": "x"})
    art = json.loads(json.dumps(r.to_artifact(), ensure_ascii=False))
    pipe = {k: v for k, v in art["pipeline"].items() if not k.startswith("_")}
    again = ResolvedRecipe(recipe_id=art["recipe_id"], recipe_sha256=art["recipe_sha256"],
                           contract_version=art["resolved_contract_version"],
                           index_run=art["index_run"], pipeline=PipelineSpec(**pipe),
                           generation=GenerationSpec(**art["generation"]),
                           chunking=ChunkingConfig(**art["chunking"]),
                           embedding=EmbedConfig(**art["embedding"]),
                           index=IndexConfig(**art["index"]),
                           overrides=art["overrides"], runtime=art["runtime"])
    assert again.resolved_hash == art["resolved_hash"] == r.resolved_hash
    assert again.retrieval_hash == art["retrieval_hash"] == r.retrieval_hash


# ── 생성 층 · retrieval_hash (2c) ───────────────────────────────────────
def test_adopted_recipe_declares_generation_used_by_r4_answer():
    """R4 answer 런이 **실제로 쓴** 값 — 전엔 생성자 기본값이라 산출물에 안 남았다."""
    g = resolve(ADOPTED).generation
    assert g is not None
    assert (g.generator, g.prompt, g.temperature, g.max_tokens) == \
        ("databricks_chat", "builtin", 0.0, 600)


def test_run_mode_is_not_config_so_all_runners_share_resolved_hash():
    """🔴 2c 정정 — 생성 여부는 **실행 모드**다. eval·pipe_check·answer 가 같은 recipe 면
    `resolved_hash` 까지 같고, 모드는 `pipeline_for()` 가 채운다."""
    r = resolve(ADOPTED)
    assert r.pipeline_for("answer").generate is True
    assert r.pipeline_for("eval").generate is False
    assert r.pipeline_for("pipe_check").generate is False
    assert r.overrides == {}
    # 해시는 모드와 무관하다 — 같은 객체에서 나오므로 러너가 달라도 같다
    assert resolve(ADOPTED, runtime={"run_mode": "answer"}).resolved_hash == r.resolved_hash


def test_generate_in_recipe_config_fails():
    d = _recipe()
    d["config"]["generate"] = False
    with pytest.raises(RecipeResolutionError, match="실행 모드"):
        resolve(d)


def test_generate_override_fails():
    """모드를 override 로 넘기면 hash 밖의 값이 구성인 척한다 — 선다."""
    with pytest.raises(RecipeResolutionError, match="generate"):
        resolve(ADOPTED, overrides={"generate": True})


def test_unknown_run_mode_fails():
    with pytest.raises(RecipeResolutionError, match="모드"):
        resolve(ADOPTED).pipeline_for("judge")


# ── 프롬프트 digest (2c 정정) ────────────────────────────────────────────
def test_prompt_digest_matches_builtin_and_file_v3():
    """recipe 가 선언한 digest = 내장 v3 = `variants/prompts/v3.json`(파일 notes 의 "같은 내용" 주장)."""
    from rag.generators.prompts import PromptTemplate
    g = resolve(ADOPTED).generation
    assert g.prompt_digest == PromptTemplate.builtin().digest()
    assert g.prompt_digest == PromptTemplate.load(
        PROJECT_ROOT / "variants" / "prompts" / "v3.json").digest()


def test_prompt_body_drift_with_same_id_fails(monkeypatch: pytest.MonkeyPatch):
    """🔴 id(v3) 그대로 본문만 바꾸면 — 선언 digest 와 달라 **선다.**"""
    import rag.generators.prompts as P
    monkeypatch.setattr(P, "BUILTIN_SYSTEM", P.BUILTIN_SYSTEM + "\n10. 추가 규칙")
    with pytest.raises(RecipeResolutionError, match="본문이 선언과 다르다"):
        resolve(ADOPTED)


def test_prompt_override_records_actual_digest():
    r = resolve(ADOPTED, overrides={"generation.prompt": "variants/prompts/v3.json"})
    assert r.overrides["generation.prompt"] == "variants/prompts/v3.json"
    # 본문이 같으므로 digest 는 recipe 와 같다 → "바뀐 축" 으로 안 남는다
    assert "generation.prompt_digest" not in r.overrides
    assert r.prompt_template().id == "v3"


def test_digest_is_part_of_resolved_hash():
    d = _recipe()
    d["generation"]["prompt_digest"] = "sha256:" + "0" * 64
    with pytest.raises(RecipeResolutionError):
        resolve(d)                                  # 선언이 틀리면 해시 이전에 선다


def test_retrieval_override_changes_retrieval_hash():
    assert resolve(ADOPTED, overrides={"retriever": "hybrid"}).retrieval_hash \
        != resolve(ADOPTED).retrieval_hash


def test_generation_override_is_prefixed_and_recorded():
    r = resolve(ADOPTED, overrides={"generation.temperature": 0.7})
    assert r.generation.temperature == 0.7
    assert r.overrides == {"generation.temperature": 0.7}
    assert r.retrieval_hash == resolve(ADOPTED).retrieval_hash


def test_unknown_generation_override_fails():
    with pytest.raises(RecipeResolutionError, match="generation.temprature"):
        resolve(ADOPTED, overrides={"generation.temprature": 0.1})


def test_generation_override_without_generation_layer_fails():
    d = _recipe()
    d.pop("generation")
    assert resolve(d).generation is None          # 층이 없어도 검색 러너는 돈다
    with pytest.raises(RecipeResolutionError, match="generation"):
        resolve(d, overrides={"generation.prompt": "builtin"})


def test_generation_missing_field_is_not_filled():
    d = _recipe()
    del d["generation"]["max_tokens"]
    with pytest.raises(RecipeResolutionError, match="max_tokens"):
        resolve(d)


# ── 계약 v2 — 실행 축 전부 (2e) ─────────────────────────────────────────
def test_contract_v2_declares_every_executing_axis():
    """값은 지금 코드가 **실제로 쓰던 것** — 바꾼 게 아니라 드러낸 것이다."""
    r = resolve(ADOPTED)
    assert r.contract_version == 2
    assert r.chunk_args() == {"table_chunker": "both", "repeat_header": True,
                              "structure_threshold": 0.8, "prose_target_tokens": 512,
                              "prose_min_tokens": 32, "block_max_chars": 3000,
                              "record_min_cells": 2}
    assert r.search_config() == {"input_source": "content", "document_prefix": "",
                                 "query_prefix": "", "metric": "cosine"}
    assert (r.index.metric, r.index.max_chars) == ("cosine", 2048)


@pytest.mark.parametrize("block", ["chunking", "embedding", "index"])
def test_required_block_missing_fails(block):
    d = _recipe()
    d.pop(block)
    with pytest.raises(RecipeResolutionError, match=block):
        resolve(d)


def test_block_field_missing_is_not_filled():
    d = _recipe()
    del d["chunking"]["block_max_chars"]
    with pytest.raises(RecipeResolutionError, match="block_max_chars"):
        resolve(d)


def test_input_source_is_not_an_axis():
    """🔴 P0-1 — 입력은 IndexCandidate 가 정한다. recipe 에 쓰면 모르는 축이다."""
    d = _recipe()
    d["embedding"]["input_source"] = "content_raw"
    with pytest.raises(RecipeResolutionError, match="input_source"):
        resolve(d)
    with pytest.raises(RecipeResolutionError, match="embedding.input_source"):
        resolve(ADOPTED, overrides={"embedding.input_source": "content"})


def test_block_override_recorded_and_changes_both_hashes():
    base = resolve(ADOPTED)
    r = resolve(ADOPTED, overrides={"chunking.block_max_chars": 2000})
    assert r.overrides == {"chunking.block_max_chars": 2000}
    assert r.chunk_args()["block_max_chars"] == 2000
    assert r.resolved_hash != base.resolved_hash
    assert r.retrieval_hash != base.retrieval_hash       # 청킹은 검색 구성이다


def test_unknown_block_override_fails():
    with pytest.raises(RecipeResolutionError, match="chunkin.x"):
        resolve(ADOPTED, overrides={"chunkin.x": 1})


# ── build_hash — 색인을 만든 구성 (2e) ──────────────────────────────────
def test_build_hash_ignores_index_name_and_query_side_axes():
    """같은 구성을 **새 접두어로 다시 빌드**하면 같은 build_hash — 그래야 대조가 된다.
    검색 축(retriever)·질의 prefix·metric 은 색인 내용을 안 바꾼다."""
    b = resolve(ADOPTED).build_hash
    assert resolve(ADOPTED, overrides={"index_run": "R4-rv2"}).build_hash == b
    assert resolve(ADOPTED, overrides={"retriever": "hybrid"}).build_hash == b
    assert resolve(ADOPTED, overrides={"embedding.query_prefix": "q: "}).build_hash == b
    assert resolve(ADOPTED, overrides={"index.metric": "dot"}).build_hash == b


@pytest.mark.parametrize("ov", [{"repeat_header": "off"}, {"table_chunker": "block"},
                                {"embed_model": "qwen3-embedding:0.6b"},
                                {"chunking.prose_target_tokens": 256},
                                {"embedding.document_prefix": "passage: "},
                                {"index.max_chars": 1024}])
def test_build_hash_changes_with_every_build_axis(ov):
    """🔴 헤더 on/off 는 id 100/100 · 본문 34/100 이었다(2b) — 설정 수준에서도 갈려야 한다."""
    assert resolve(ADOPTED, overrides=ov).build_hash != resolve(ADOPTED).build_hash
