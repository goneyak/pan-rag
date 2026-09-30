"""`_BUILTIN_MODULES` 누락 검사.

🔴 **실증된 결함** `[2026-09-18]` — `rag.rerankers` · `rag.generators` 가 목록에 없어서
`registry.available()` 이 **부품 0** 으로 보였다. `./run.sh parts` 도 0 으로 찍었고,
그걸 보고 *"리랭커·생성기가 설치 안 됐다"* 고 **오진**했다.
코드도 `@registry.register` 도 멀쩡했고 **목록에 두 줄이 없었을 뿐**이다.

`registry.py` 자신이 그 줄 옆에 *"빠뜨리면 조용히 안 보인다"* 고 적어뒀는데 —
**경고만 있고 검사는 없었다.** 경고로 못 막는 것을 검사로 막는다.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rag import registry

REPO = Path(__file__).resolve().parents[2]


PROBE = """
import importlib, json, pkgutil, sys
sys.path.insert(0, %r)
import rag
from rag import registry

registry.load_builtins()
loaded = {k: set(v) for k, v in registry.available().items()}

missed = {}
for mod in pkgutil.iter_modules(rag.__path__):
    if not mod.ispkg or mod.name == "tests":
        continue
    name = "rag." + mod.name
    try:
        importlib.import_module(name)
    except ImportError:
        continue                      # 의존성 없음 — **미구현과 다른 사실**이다
    now = {k: set(v) for k, v in registry.available().items()}
    new = {k: sorted(now[k] - loaded.get(k, set()))
           for k in now if now[k] - loaded.get(k, set())}
    if new:
        missed[name] = new
    loaded = now
print(json.dumps(missed, ensure_ascii=False))
"""


def test_no_implementation_package_is_left_out():
    """🔴 **부작용으로 등록하는 패키지를 직접 import 했을 때 새 부품이 나오면 안 된다.**

    나온다면 `load_builtins()` 가 그 패키지를 안 부른 것이고,
    그 부품은 **Spec 에서 이름으로 고를 수 없다** — 있는데 없는 것처럼 보인다.

    🔴 **별도 인터프리터에서 잰다** `[실측 2026-09-18]` — `registry` 는 **전역 가변 상태**라
    같은 세션의 다른 테스트가 이미 `rag.generators` 를 import 해버리면 증분이 0이 되고,
    **한 줄을 빼도 통과한다.** 첫 판이 정확히 그렇게 **잡지 못했다.**
    (`test_paths.py` 가 같은 이유로 subprocess 를 쓴다.)

    ▲ 이름 `grep` 으로 세지 않는다 — docstring 에 `registry.register` 를 **언급만** 하는
    패키지(`rag.normalize`)가 있어서 거짓 양성이 난다. **실제로 import 해서 잰다.**
    """
    r = subprocess.run([sys.executable, "-c", PROBE % str(REPO)],
                       capture_output=True, text=True, cwd=REPO, timeout=120)
    assert r.returncode == 0, r.stderr[-600:]
    missed = json.loads(r.stdout.strip().splitlines()[-1])
    assert not missed, (
        f"`_BUILTIN_MODULES` 에 빠진 구현 패키지: {missed} — "
        f"등록은 되는데 `load_builtins()` 가 안 불러서 **Spec 이 이름으로 못 고른다**")


def test_generator_and_reranker_are_reachable():
    """회귀 못박기 — 이 둘이 실제로 빠졌던 것이다."""
    registry.load_builtins()
    av = registry.available()
    assert "databricks_chat" in av["generator"]
    assert {"bge_m3_colbert", "bge_reranker_v2_m3", "llm_pointwise"} <= set(av["reranker"])


def test_capability_separates_unusable_from_absent():
    """🔴 **등록됨 ≠ 쓸 수 있음.** 둘을 뭉개면 *"있다"* 가 거짓이 된다.

    실측 2026-09-18: 리랭커 3종이 전부 **등록**되지만 `FlagEmbedding` 이 없어
    2종은 **못 쓴다**. `llm_pointwise` 만 쓸 수 있다.
    """
    registry.load_builtins()
    caps = {n: registry.get("reranker", n).capability()
            for n in registry.available()["reranker"]}
    assert all("available" in c for c in caps.values()), \
        "capability() 가 쓸 수 있는지 답하지 않으면 '등록됨' 이 '쓸 수 있음' 으로 읽힌다"
