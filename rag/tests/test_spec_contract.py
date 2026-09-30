"""ExperimentSpec · RunManifest 계약 테스트."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rag.contract import ExperimentSpec, RunManifest, RunStatus, load_spec

# Spec 은 코드가 아니라 **이번 판의 선택**이므로 variants/ 에 산다.
# rag/ 안에 두면 "코드를 고친 것" 과 "값을 바꾼 것" 이 같은 git diff 에 뒤엉키고,
# 그 순간 실험규칙 1(한 번에 한 레버만, 실행 전 diff 로 확인)이 검사 불가능해진다.
SPEC = Path(__file__).resolve().parents[2] / "variants" / "EXAMPLE.yaml"


def _spec_dict() -> dict:
    return yaml.safe_load(SPEC.read_text(encoding="utf-8"))


def test_example_spec_loads() -> None:
    s = load_spec(SPEC)
    assert s.experiment_id == "EXP-000-EXAMPLE"
    assert s.parsers.lanes["prose"].chain == ["databricks", "pypdf"]  # 체인이다, 스칼라가 아니다 (D-016)
    assert "target_tokens" in s.chunker["prose"].params
    assert "target_tokens" not in s.chunker["table"].params          # 레인마다 축이 다르다
    assert s.chunker["prose"].id == "flow"                           # 구조 패턴 이름 (D-017)
    assert s.chunker["table"].id == "block"
    assert s.chunker["prose"].topology.value == "flat"               # 축 ⑦ (D-019)
    assert set(s.chunker) == set(s.parsers.lanes) == {"prose", "table", "figure"}
    assert s.normalizer.rules                                        # 정규화가 실험 축에 있다


def test_runtime_field_in_spec_is_rejected() -> None:
    """Spec 에 실행 결과를 되쓰는 것을 막는다 — 그게 Spec/Manifest 분리의 요점."""
    d = _spec_dict()
    d["git_commit"] = "abcd1234"
    with pytest.raises(ValidationError):
        ExperimentSpec.model_validate(d)


def test_selection_pointing_to_undeclared_parser_is_blocked() -> None:
    """선언 안 한 파서를 선택 정책이 가리키면 런타임에 조용히 빈 결과가 나온다."""
    d = _spec_dict()
    d["parsers"]["selection"]["by_element_type"]["table"] = ["mineru"]
    with pytest.raises(ValidationError, match="선언 안 된 파서"):
        ExperimentSpec.model_validate(d)


def test_lane_mismatch_is_blocked() -> None:
    """파서는 도는데 청커가 없는 레인이 있으면 그 산출물이 조용히 버려진다."""
    d = _spec_dict()
    del d["chunker"]["table"]
    with pytest.raises(ValidationError, match="레인이 어긋난다"):
        ExperimentSpec.model_validate(d)


def test_final_k_over_pool_is_blocked() -> None:
    d = _spec_dict()
    d["retriever"]["final_k"] = 999
    with pytest.raises(ValidationError, match="후보 합"):
        ExperimentSpec.model_validate(d)


def test_duplicate_normalization_rule_is_blocked() -> None:
    d = _spec_dict()
    d["normalizer"]["rules"].append("strip_intra_char_space")
    with pytest.raises(ValidationError, match="중복"):
        ExperimentSpec.model_validate(d)


def test_dry_run_manifest_cannot_report_counts() -> None:
    """dry-run 이 산출물 건수를 적으면 실전 런과 구분이 안 된다."""
    now = datetime(2026, 9, 13, 16, 0)
    with pytest.raises(ValidationError, match="dry_run 인데 counts"):
        RunManifest(run_id="r", experiment_id="E", spec_path="p", spec_hash="h",
                    status=RunStatus.DRY_RUN, started_at=now, finished_at=now,
                    schema_version="0.1.0", python_version="3.12.0", platform="darwin",
                    counts={"chunks": 100})


def test_commit_without_dirty_flag_is_blocked() -> None:
    """dirty 여부가 없으면 '이 커밋으로 재현된다' 가 거짓이 될 수 있다."""
    now = datetime(2026, 9, 13, 16, 0)
    with pytest.raises(ValidationError, match="git_dirty"):
        RunManifest(run_id="r", experiment_id="E", spec_path="p", spec_hash="h",
                    status=RunStatus.DONE, started_at=now, finished_at=now,
                    schema_version="0.1.0", python_version="3.12.0", platform="darwin",
                    git_commit="abcd1234")


def test_bad_refiner_order_is_blocked():
    """🔴 실증 — overlap 이 붙인 꼬리를 adjacent_merge 가 또 붙여 **내용이 중복된다.**"""
    from rag.contract.validate import _bad_refiner_order

    class _S:
        refiner = [type("R", (), {"id": "overlap"})(),
                   type("R", (), {"id": "adjacent_merge"})()]
    assert _bad_refiner_order(_S()) and "순서 충돌" in _bad_refiner_order(_S())[0]

    class _OK:
        refiner = [type("R", (), {"id": "adjacent_merge"})(),
                   type("R", (), {"id": "overlap"})()]
    assert _bad_refiner_order(_OK()) == []


def test_model_policies_are_consistent():
    """🔴 **prefix 는 모델마다 반대다.** 정책과 값이 어긋나면 조용히 틀린다 (D-023)."""
    from rag.embedders.capability import MODEL_POLICIES
    for key, p in MODEL_POLICIES.items():
        assert p.model_key == key, f"{key}: model_key 불일치"
        if p.prefix_required:
            assert p.document_prefix or p.query_prefix, \
                f"{key}: prefix 필수인데 권장값이 비어 있다"
        if p.matryoshka_dims:
            assert p.dimension in p.matryoshka_dims, \
                f"{key}: matryoshka 목록에 기본 차원이 없다"


def test_only_measured_policies_are_marked_measured():
    """🔴 **확인한 것과 읽은 것을 섞지 않는다.** 지금 실측한 모델은 bge-m3 하나뿐이다."""
    from rag.embedders.capability import MODEL_POLICIES, PolicyStatus
    measured = [k for k, p in MODEL_POLICIES.items()
                if p.policy_status is PolicyStatus.MEASURED]
    assert sorted(measured) == ["bge-m3", "qwen3-embedding-0.6b"], (
        f"실측한 모델만 measured 여야 한다 — 지금: {sorted(measured)}. "
        "새 모델을 등재하면 기본값 unverified 또는 documented 로 둔다")


def test_api_and_visual_models_are_flagged():
    """`api` 는 원문이 밖으로 나가고(D-016), `visual` 은 파이프라인을 우회한다."""
    from rag.embedders.capability import MODEL_POLICIES, Hosting, Modality
    assert MODEL_POLICIES["voyage-4-large"].hosting is Hosting.API
    assert MODEL_POLICIES["colqwen2"].modality is Modality.VISUAL
    assert MODEL_POLICIES["bge-m3"].hosting is Hosting.LOCAL
    assert MODEL_POLICIES["bge-m3"].modality is Modality.TEXT


def test_policy_lookup_strips_tag_and_path():
    """`BAAI/bge-m3` · `bge-m3:latest` 가 같은 정책을 찾아야 한다."""
    from rag.embedders.capability import policy_for
    for name in ("bge-m3", "bge-m3:latest", "BAAI/bge-m3", "BAAI/bge-m3:f16"):
        assert policy_for(name) is not None and policy_for(name).model_key == "bge-m3"
    assert policy_for("듣보모델-v9") is None      # 모르면 None — 임의 기본값을 씌우지 않는다


# ── 필드 상태 (P0-2 2e) ─────────────────────────────────────────────────
def test_every_spec_field_has_a_status():
    """🔴 선언할 수 있다는 이유로 실행된 것처럼 보이면 안 된다 — 전 필드에 상태가 있어야 한다."""
    from rag.contract.experiment import FIELD_STATUS
    assert set(FIELD_STATUS) == set(ExperimentSpec.model_fields)


def test_parser_orchestration_is_marked_not_wired():
    from rag.contract.experiment import FIELD_STATUS, FieldStatus
    assert FIELD_STATUS["parsers"][0] is FieldStatus.DECLARED_BUT_NOT_WIRED
    assert FIELD_STATUS["refiner"][0] is FieldStatus.DECLARED_BUT_NOT_WIRED
