"""P-067 ⑧ · P0-8b — 활성 planner 정책은 recipe 의 `planner` 블록이고 해시에 든다. 없으면 해시 불변."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rag.pipeline.resolved import RecipeResolutionError, resolve
from rag.paths import PROJECT_ROOT as ROOT

ADOPTED = ROOT / "recipes" / "mgmt-slides-v1.json"


def _with_planner(tmp_path, policy_text: str, digest: str | None = None) -> dict:
    rules = tmp_path / "rules.yaml"
    rules.write_text(policy_text, encoding="utf-8")
    d = json.loads(ADOPTED.read_text(encoding="utf-8"))
    actual = "sha256:" + hashlib.sha256(rules.read_bytes()).hexdigest()
    d["planner"] = {"policy_id": "p1", "policy": str(rules.relative_to(ROOT)) if rules.is_relative_to(ROOT) else str(rules),
                    "policy_digest": digest or actual}
    return d


def test_no_planner_block_keeps_hash():
    # 🔴 planner 없음 = 규칙 0 = 동작 동일 → 옛 런과 같은 resolved_hash 여야 한다
    r = resolve(ADOPTED)
    assert r.planner is None
    assert "planner" not in r.algorithmic()
    # P-071(2026-09-29) 로 후보 풀 값 4개가 pipeline 에 명시돼 해시가 바뀌었다 — 옛 bd75bf43b112 · 지금 81df7a88faf5
    assert r.resolved_hash.startswith("81df7a88faf5")


def test_planner_block_enters_hash_and_verifies_digest(tmp_path, monkeypatch):
    import rag.pipeline.resolved as m
    monkeypatch.setattr(m, "_resolve_root", lambda: Path("/"))
    rules = tmp_path / "rules.yaml"
    rules.write_text("capability_rules: []\n", encoding="utf-8")
    d = json.loads(ADOPTED.read_text(encoding="utf-8"))
    actual = "sha256:" + hashlib.sha256(rules.read_bytes()).hexdigest()
    d["planner"] = {"policy_id": "p1", "policy": str(rules).lstrip("/"), "policy_digest": actual}
    r = resolve(d, recipe_sha256="x")
    assert r.planner is not None and "planner" in r.algorithmic()
    assert r.resolved_hash != resolve(ADOPTED).resolved_hash       # 정책이 있으면 다른 구성이다 — 정상
    d["planner"]["policy_digest"] = "sha256:" + "0" * 64
    with pytest.raises(RecipeResolutionError, match="선언과 다르다"):
        resolve(d, recipe_sha256="x")


def test_build_planner_reads_only_recipe_policy(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "runners"))
    from wiring import build_planner
    assert build_planner(resolve(ADOPTED)).rules == []
