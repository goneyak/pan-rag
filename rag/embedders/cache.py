"""임베딩 캐시 — **같은 문자열을 같은 모델에 두 번 넣지 않는다.**

🔴 **왜 필요한가.** 이 프로젝트의 반복 단위는 **run** 인데, 상류(청킹·표현)를 바꾸는 실험은
**재청킹 → 재임베딩 → 재색인**을 통째로 요구한다. 그런데 `[실측 2026-09-15]` lane 분포를
재보니 표는 **12.1%**(231/1,911)뿐이다 — 표 청킹만 바꾸는 실험에서 **나머지 87.9% 는
글자 하나 안 바뀐다.** 그걸 매번 다시 임베딩하고 있었다.

## 키가 공간을 포함한다 — 이게 안전장치의 전부다

키는 `EmbedderBase._cache_key()` 가 만든다(D-014 ②): **입력 해시 + 부품 + 버전 +
해결된 설정 + 모델 digest + 정밀도**. 모델이나 `input_source`·`prefix` 가 하나라도 다르면
**다른 키**라 캐시가 안 맞는다.

🔴 **이 키를 느슨하게 만들면 색인이 조용히 오염된다** — 옛 벡터를 새 설정 결과로 쓰게 되고,
그건 `check_compatible` 도 못 잡는다(artifact 메타는 새 설정으로 적히므로).
**키를 고칠 일이 있으면 캐시를 통째로 버린다.**

## 왜 키별 파일인가

단일 `.npz` 는 통째 쓰기라 중간에 죽으면 전부 잃고, 차원이 다른 모델을 섞을 수 없다.
키별 파일은 **부분 실패에 안전**하고 모델을 섞어도 된다. 파일 수가 늘지만
임베딩 한 번(네트워크 왕복)보다 파일 I/O 한 번이 훨씬 싸다.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# 🔴 **numpy 를 최상단에서 끌어오지 않는다** (D-036). `rag/embedders/__init__.py` 가
# 이 모듈을 import 하므로, 여기서 numpy 를 물면 **계약 테스트가 통째로 죽는다.**
# `[실측 2026-09-15]` 실제로 죽였다 — `1 error during collection`


class VectorCache:
    """`cache_key → (벡터, 메타)`. **키가 곧 공간**이라 잘못 섞일 수 없다."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0
        self.writes = 0

    def _path(self, key: str) -> Path:
        # 앞 2글자로 샤딩 — 한 디렉토리에 수천 개가 쌓이면 조회가 느려진다
        return self.root / key[:2] / key

    def get(self, key: str) -> tuple[list[float], dict[str, Any]] | None:
        p = self._path(key)
        vec, meta = p.with_suffix(".npy"), p.with_suffix(".json")
        if not (vec.exists() and meta.exists()):
            self.misses += 1
            return None
        try:
            import numpy as np
            v = np.load(vec)
            m = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:                                      # noqa: BLE001
            # 🔴 깨진 캐시는 **미스로 떨어뜨린다.** 여기서 죽으면 캐시가 파이프라인을
            # 멈추게 되는데, 캐시는 **없어도 되는 것**이어야 한다
            self.misses += 1
            return None
        self.hits += 1
        return v.tolist(), m

    def put(self, key: str, vector: list[float], meta: dict[str, Any]) -> None:
        p = self._path(key)
        import numpy as np
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p.with_suffix(".npy"), np.asarray(vector, dtype=np.float32))
        p.with_suffix(".json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        self.writes += 1

    def stats(self) -> dict[str, Any]:
        n = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes,
                "hit_rate": round(self.hits / n, 4) if n else None}

    def report(self) -> str:
        s = self.stats()
        if not s["hits"] and not s["misses"]:
            return "■ 캐시 — 조회 없음"
        return (f"■ 캐시 — 적중 {s['hits']} · 미스 {s['misses']} · 저장 {s['writes']}"
                f" · 적중률 **{(s['hit_rate'] or 0) * 100:.1f}%**")
