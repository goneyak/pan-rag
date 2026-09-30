"""judge 구성은 recipe 밖 · 따로 해시 (이월 "judge 구성")."""
import pytest
from pydantic import ValidationError

from rag.evaluation.config import EvaluationConfig
from rag.paths import PROJECT_ROOT as ROOT


def test_example_loads_and_hashes():
    c = EvaluationConfig.load(ROOT / "corpus.example" / "evaluation.yaml")
    assert c.judge_max_tokens >= 2048 and len(c.evaluation_hash()) == 64
    assert c.to_artifact()["evaluation_hash"] == c.evaluation_hash()


def test_hash_changes_with_judge_model():
    a = EvaluationConfig(judge_model="m1", judge_max_tokens=2048)
    b = EvaluationConfig(judge_model="m2", judge_max_tokens=2048)
    assert a.evaluation_hash() != b.evaluation_hash()


def test_unknown_scorer_rejected():
    with pytest.raises(ValidationError):
        EvaluationConfig(judge_model="m", judge_max_tokens=1, scorer="magic")
