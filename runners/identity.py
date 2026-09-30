"""**실행 정체성(identity/provenance) 축을 해석하는 유일한 자리** (audit C4-A).

🔴 **왜 생겼나 — `[09-21 audit]`.** 같은 축이 네 파일에서 각자 기본값을 갖고 있었다.

    RAGKIT_EMBED_MODEL='bge-m3'   embed_run · wiring(2곳) · exp_run
    RAGKIT_INDEX_RUN='R2'         eval_run  · exp_run
    RAGKIT_VERIFIER='reviewer-a'  golden_fixes · golden_migrate

**한 곳만 `required` 로 바꾸면 C4 는 사라지는 게 아니라 자리를 옮긴다.**
그래서 해석을 여기로 모으고, 기본값을 **전부 없앴다.**

## 🔴 왜 이 셋만인가 — *"무엇을 실행했는지"* 를 바꾸는 값이다

| 축 | 안 주고 임의로 골라지면 |
|---|---|
| `EMBED_MODEL` | **색인과 질의가 다른 공간**이 된다. 게이트가 막아줬지만 막히지 않았다면 그럴듯한 숫자가 나오고 전부 거짓이다 |
| `INDEX_RUN` | **다른 artifact** 를 읽는다. `[09-21 실측]` 기본값 `R2` 라 정정 레인(R3)을 쓰려면 매번 환경변수를 줘야 했고, **안 주면 조용히 다른 색인을 썼다** |
| `VERIFIER` | 검증 기록의 **actor 가 가짜**가 된다. 아무도 안 한 검증이 누군가 한 것으로 남는다 |

▲ **알고리즘 선택값(`TABLE_CHUNKER`·`REPEAT_HEADER`)은 여기 없다.** 그건 *"어떻게
계산할까"* 지 *"무엇을 실행했나"* 가 아니다. 기본값이 있어도 되는 종류고,
제자리는 Recipe/Spec 이다 — **측정 뒤에 정한다** (지금 옮기면 추정 설계다).
"""
from __future__ import annotations

import os

#: 축 이름 → (무엇인가, 안 주면 무엇이 깨지나)
#: 🔴 **`RAGKIT_EMBED_MODEL`·`RAGKIT_INDEX_RUN` 은 여기서 뺐다** (P0-2 2e) — 둘 다 이제
#: **recipe 축**이다(`ResolvedRecipe.pipeline.embed_model` · `index_run`). env 로 주면 러너가
#: 선다(`wiring.reject_legacy_env`). 남은 것은 **알고리즘이 아닌 identity** — 검증자뿐이다
AXES = {
    "RAGKIT_VERIFIER": ("검증자",
                        "검증 기록의 **actor 가 가짜**가 된다"),
}


class IdentityNotDeclared(SystemExit):
    """🔴 **모르면 고르지 않고 선다.** 조용한 기본값이 이 프로젝트가 겪은 사고의 형태다."""

    def __init__(self, env: str) -> None:
        what, breaks = AXES[env]
        super().__init__(
            f"\n🔴 **{env} 를 안 줬다** ({what}).\n"
            f"   안 주고 임의로 고르면 {breaks}.\n"
            f"   ⇒ {env}=<값> 을 명시한다. **기본값은 없다** (audit C4-A).\n")


def require(env: str) -> str:
    """선언되지 않았으면 **선다.** 빈 문자열도 선언이 아니다."""
    if env not in AXES:
        raise KeyError(f"identity 축이 아니다 — {env}")
    v = (os.environ.get(env) or "").strip()
    if not v:
        raise IdentityNotDeclared(env)
    return v


# 🔴 `embed_model()`·`index_run()` 을 지웠다 (P0-2 2e) — 호출자가 0 이 됐고, 남겨두면
# **불리는 순간 env 를 읽는 두 번째 설정 통로**다


def verifier() -> str:
    return require("RAGKIT_VERIFIER")


def declared() -> dict[str, str]:
    """지금 선언된 것들. **런 기록에 싣는다** — 구성이 결과 안에 있어야 한다."""
    return {k: os.environ[k] for k in AXES if os.environ.get(k)}
