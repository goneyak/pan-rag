"""F02 · 색인 차원 게이트는 **모델 차원을 박지 않는다** (2026-09-29).

전엔 `embed_run` 게이트가 `V.shape[1] != 1024` 였다 — bge-m3 관례가 범용 게이트에 남아
768차원 임베더의 유효한 벡터를 전부 거부했다(외부 리뷰 재현). 기대 차원은 결과가 스스로
선언한 `EmbeddingResult.dimension` 과 요청한 절단 차원 `config["dimension"]` 에서만 온다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runners"))

from embed_run import dimension_mismatch                                    # noqa: E402
from rag.schema.embedding import EmbeddingResult                            # noqa: E402


def _res(n, dim):
    return [EmbeddingResult(chunk_id=f"c{i}", vector_ref=f"npy://e.npy#{i}", input_hash="h",
                            input_source="content", document_prefix="", embedder_id="hf",
                            model_id="m", model_digest="d", dimension=dim, cache_key="k",
                            l2_norm=1.0, normalized=True) for i in range(n)]


def test_768_dimension_passes():
    assert dimension_mismatch(_res(4, 768), np.ones((4, 768), np.float32), {}) == 0


def test_1024_still_passes():
    assert dimension_mismatch(_res(2, 1024), np.ones((2, 1024), np.float32), {}) == 0


def test_declared_dimension_disagrees_with_matrix():
    assert dimension_mismatch(_res(3, 1024), np.ones((3, 768), np.float32), {}) == 3


def test_requested_truncation_is_enforced():
    # Matryoshka 절단을 요청했는데 행렬이 원래 차원이면 전부 어긋난 것이다
    assert dimension_mismatch(_res(2, 768), np.ones((2, 768), np.float32), {"dimension": 256}) == 2


def test_empty_matrix_does_not_pass_silently():
    assert dimension_mismatch([], np.asarray([], np.float32), {}) == 1
