"""Databricks Foundation Model serving(`llm/v1/chat`) 어댑터.

`[실측 2026-09-15]` 이 워크스페이스에 `llm/v1/chat` endpoint 가 **20개 READY** 다
(claude-sonnet-5 · opus-5 · gemma-3-12b · llama-4-maverick · gpt-oss-120b 등).
🔴 **임베딩 쪽과 다르다** — `llm/v1/embeddings` 는 `bge-large-en`·`gte-large-en` **둘뿐이고
영어 전용**이라 HANDOFF 에 "Databricks 경로는 닫혀 있다" 고 적힌 것이다. 생성은 열려 있다.

▲ **근거 본문이 외부로 나간다.** 이 코퍼스는 공개 문서(경제전망보고서)라 민감도가 낮고
파싱도 이미 Databricks `ai_parse_document` 를 거쳤다. **고객사 문서에는 같은 판단을
다시 해야 한다** — 여기서 한 결정이 선례가 되지 않게 한다.

의존성을 새로 깔지 않는다 — `urllib` + `~/.databrickscfg`.
"""
from __future__ import annotations

import configparser
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from rag import registry
from rag.guards.transport import EgressDenied, require_external, serving_url, open_external
from rag.generators.base import AnswerResult, ContextChunk, GeneratorBase
from rag.generators.prompts import BUILTIN_SYSTEM, BUILTIN_USER, PromptTemplate

# 🔴 **기권 표현을 계약으로 고정한다.** 처음엔 프롬프트가 "근거 없음" 을 요구하고
# 감지도 그 문자열로 했는데, 모델이 *"나와 있지 않습니다"* 라고 답해 **기권을 기권으로
# 못 셌다**(실측 V15). 기권 능력(`no_answer`·`false_premise`)을 재려면 이 감지가 정확해야 한다.
# 처방 둘을 같이 쓴다 — ① 프롬프트에 **정확한 표지**를 요구하고 ② 감지는 **여러 표현**을 본다.
ABSTAIN_TOKEN = "[근거없음]"
ABSTAIN_PATTERNS = (
    ABSTAIN_TOKEN, "근거 없음", "근거없음",
    "나와 있지 않", "나와있지 않", "찾을 수 없", "확인할 수 없",
    "알 수 없", "언급되지 않", "포함되어 있지 않", "제시되지 않",
)

def _content_text(msg: dict) -> str:
    """응답 본문을 문자열로. **`content` 가 리스트로 오는 모델이 있다**(추론형).
    `[{"type":"reasoning",...},{"type":"text","text":"..."}]` → 텍스트 조각만 이어붙인다.
    문자열로 가정하면 죽는다(실측 2026-09-15 · judge 에서 먼저 터졌다)."""
    c = msg.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c
                         if isinstance(b, dict) and b.get("text"))
    return str(c)


# 🔴 프롬프트 **정본은 `rag/generators/prompts.py`** 다. 여기 상수로 두면 실험 변수로
# 못 쓰고 `diff` 도 안 된다 (D-045). 아래 두 이름은 **하위호환 별칭**일 뿐이다
SYSTEM = BUILTIN_SYSTEM
USER = BUILTIN_USER


@registry.register("generator", "databricks_chat")
class DatabricksChatGenerator(GeneratorBase):
    generator_id = "databricks_chat"
    version = "1"

    def __init__(self, model: str = "databricks-llama-4-maverick",
                 # 🔴 **프로필 기본값을 박지 않는다** `[2026-09-18]` — 앞 판은 특정 코퍼스의
                 # 워크스페이스 프로필 이름이 박혀 있었다. **배포본을 받는 사람에겐 없는
                 # 프로필**이고, 이름 자체가 그 코퍼스를 지목한다(반출).
                 # `None` 이면 Databricks 표준(`DATABRICKS_CONFIG_PROFILE` → `DEFAULT`)을 쓴다
                 profile: str | None = None, max_tokens: int = 600,
                 temperature: float = 0.0, timeout: int = 180,
                 max_context_chars: int = 12000,
                 prompt: PromptTemplate | None = None, governance=None) -> None:
        """`max_context_chars` 는 **근거 전체의 상한**이다.

        🔴 이 코퍼스에 **32,792자 청크**가 있다(HANDOFF 함정). 상한 없이 넣으면
        한 청크가 컨텍스트를 다 먹고 나머지 근거가 잘린다 — 그러면 "검색이 5개를 줬는데
        생성이 1개만 봤다" 가 되고, 그 사실이 안 남으면 원인을 못 짚는다.
        **자른 사실은 `AnswerResult.raw_meta` 에 남긴다.**
        """
        self.governance = governance
        self.model = model
        # 표준 우선순위: 인자 → `DATABRICKS_CONFIG_PROFILE` → `DEFAULT`.
        # **코퍼스 고유 이름이 코드에 남지 않는다** — 받는 사람이 자기 환경에서 정한다
        self.profile = profile or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_context_chars = max_context_chars
        # 프롬프트는 **판본**이다. 안 주면 내장 기본 (D-045)
        self.prompt = prompt or PromptTemplate.builtin()
        self._host: str | None = None
        self._token: str | None = None

    # ── 인증 ────────────────────────────────────────────────────────────
    def _auth(self) -> tuple[str, str]:
        if self._host and self._token:
            return self._host, self._token
        h, t = os.environ.get("DATABRICKS_HOST"), os.environ.get("DATABRICKS_TOKEN")
        if not (h and t):
            c = configparser.ConfigParser()
            c.read(Path.home() / ".databrickscfg")
            if self.profile not in c:
                raise RuntimeError(f"~/.databrickscfg 에 [{self.profile}] 이 없다")
            h, t = c[self.profile].get("host"), c[self.profile].get("token")
        if not (h and t):
            raise RuntimeError("Databricks host/token 을 못 찾았다")
        self._host, self._token = h.rstrip("/"), t
        return self._host, self._token

    @classmethod
    def capability(cls) -> dict[str, Any]:
        try:
            c = configparser.ConfigParser()
            c.read(Path.home() / ".databrickscfg")
            ok = any("token" in c[s] for s in c.sections())
        except Exception as exc:
            return {"available": False, "reason": str(exc)}
        return {"available": ok, "reason": None if ok else "~/.databrickscfg 에 token 이 없다"}

    # 🔴 **컨텍스트 조립이 여기 없다** `[09-21 · 층 10 분리]`.
    # 후보 선택 · 버림 · 자름 · 문자 예산 · 포맷은 `rag/context/builder.py` 가 소유한다.
    # 전엔 이 어댑터가 전부 갖고 있어서 **컨텍스트 정책을 바꾸는 실험이 생성기 어댑터를
    # 고치는 일**이었다 — 어댑터가 둘이 되는 순간 정책도 둘이 된다.
    # ⇒ 이 클래스는 이제 **프롬프트를 만들고 호출한다.** 그게 전부다.

    # ── 생성 ────────────────────────────────────────────────────────────
    def generate(self, query: str, contexts: Sequence[ContextChunk] | Any,
                 case_id: str = "") -> AnswerResult:
        """`contexts` 는 **`ContextPackage`** 다.

        ▲ `ContextChunk` 목록도 받는다 — 그러면 **기본 예산으로 여기서 조립**한다.
        호출자가 층 10 을 안 태운 경우를 조용히 통과시키지 않기 위해 그 사실이
        `raw_meta["context_builder"]` 에 남는다.
        """
        from rag.context import ContextBuilder, ContextPackage
        if not isinstance(contexts, ContextPackage):
            pkg = ContextBuilder(context_k=len(contexts),
                                 max_context_chars=self.max_context_chars).assemble(contexts)
            pkg_source = "fallback"       # 🔴 층 10 을 안 태웠다는 사실을 남긴다
        else:
            pkg = contexts
            pkg_source = "context_builder"
        ctx, meta = pkg.context, pkg.raw_meta()
        meta["context_builder"] = pkg_source
        from rag.contract.run_evidence import delivered_record, digest
        meta["delivered_fragments"] = delivered_record(pkg)
        meta["rendered_context_sha256"] = digest(ctx.encode("utf-8"))
        gate = require_external(self.governance, destination="external_llm:generation",
                                query=query, context=pkg.delivered_pairs())
        meta["egress"] = {"verdict": gate.verdict.value, **gate.stats}
        host, token = self._auth()
        payload = {
            "messages": [{"role": "system", "content": self.prompt.system},
                         # 🔴 `format` 이 아니라 치환이다 — 프롬프트에 `{1}` 이 있으면
                         # `format` 은 조용히 죽거나 엉뚱하게 바꾼다
                         {"role": "user", "content": self.prompt.render_user(query, ctx)}],
            "max_tokens": self.max_tokens,
        }
        # 🔴 **모델마다 받는 인자가 다르다** — `claude-*` 는 `temperature` 를 거부한다
        # (실측: `BAD_REQUEST: Model us.anthropic.claude-sonnet-5 does not support the
        # temperature parameter.`). 보내면 **400 전건 실패**다
        if "claude" not in self.model:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode()
        meta["request_sha256"] = digest(body)
        req = urllib.request.Request(
            serving_url(host, self.model), data=body,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        try:
            with open_external(req, timeout=self.timeout) as r:
                d = json.load(r)
            ans = _content_text((d.get("choices") or [{}])[0].get("message", {})).strip()
            meta["usage"] = d.get("usage", {})
            err = None
        except EgressDenied:
            raise
        except urllib.error.HTTPError as e:
            ans, err = "", f"HTTP {e.code}"
        except Exception as e:                                   # noqa: BLE001
            ans, err = "", f"{type(e).__name__}: generation transport failed"

        return AnswerResult(
            case_id=case_id, query=query, answer=ans,
            context_ids=meta["used"], context_chars=meta["context_chars"],
            n_context=len(meta["used"]),
            generator_id=self.generator_id, model=self.model,
            prompt_id=self.prompt.id,
            # 🔴 스스로 기권했나 — 기권 능력의 재료다. **여러 표현을 본다**(위 주석)
            abstained=any(p in ans for p in ABSTAIN_PATTERNS),
            error=err, raw_meta=meta)
