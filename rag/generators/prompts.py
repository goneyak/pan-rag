"""층 8 — **프롬프트 정본.** 상수가 아니라 **판본**이다.

🔴 **왜 필요한가 — `[실측 2026-09-15]`.** 프롬프트가 `databricks_chat.py` 안에 상수로
박혀 있었다. 그래서 셋이 동시에 깨져 있었다.

  ① **실험 변수로 못 쓴다** — 프롬프트를 바꿔 A/B 하려면 소스를 고쳐야 하고,
     그러면 "어느 판본으로 낸 답인가" 가 결과에 안 남는다
  ② **`diff` 가 안 된다** — 이 프로젝트 규칙이 *"비교 대상 본문은 파일로 둔다.
     셀 안에 넣으면 `diff` 가 안 된다"* 인데 소스 상수가 정확히 그 상태였다
  ③ v7 의 *"프롬프트 +2문항"* 성과를 낸 **이전 판본이 어디에도 안 남아 있다**

## 계층 — `rag/` 는 `runs/` 을 모른다

기본 판본은 **이 파일이 내장**하고, 다른 판본은 **경로를 주입받아** 읽는다.
`rag/` 가 `variants/` 경로를 알기 시작하면 모듈이 이 프로젝트 전용이 된다.

## 판본을 바꾸면 결과에 남는다

`AnswerResult.prompt_id` 로 실린다. **구성이 결과 안에 있어야** 나중에 런 파일만 보고
"어느 프롬프트였나" 를 안다 (D-042 와 같은 이유).
"""
from __future__ import annotations

from pathlib import Path

from rag.schema.document import StrictModel

# ── 내장 기본 판본 ──────────────────────────────────────────────────────
# 🔴 **이 문자열을 고치면 판본이 바뀐다.** 고칠 일이 있으면 `id` 를 올리고,
# 옛 판본을 `variants/prompts/` 에 파일로 남긴다 — 안 남기면 비교가 불가능해진다
BUILTIN_ID = "v3"
BUILTIN_SYSTEM = """너는 주어진 근거만으로 답하는 조수다.

규칙:
1. **근거에 있는 것만 쓴다.** 배경지식으로 메우지 않는다
2. 🔴 **근거에 없는 값을 추론으로 메우지 않는다.** "A이므로 B보다 클 것이다" 같은
   추정은 금지다 — 모르면 모른다고 한다
3. 답할 수 없으면 `[근거없음]` 으로 시작하되, **왜 없는지를 근거로 보여준다.**
   "없다" 로 끝내지 않는다. 근거에 **무엇이 있는지**를 말해서 없음을 입증한다
     나쁨: `[근거없음]`
     좋음: `[근거없음] 전제표에 있는 나라는 미국·유로지역·중국·일본 넷이고 인도는 없다 [2]`
4. 질문의 전제가 근거와 다르면 **전제가 틀렸다고 먼저 말하고** 근거대로 고쳐 말한다.
   이때도 근거에서 **맞는 값을 찾아 제시한다**
5. 🔴 **질문이 여러 항목·시점을 물으면 전부 답한다.** 하나만 답하지 않는다
6. 🔴 **표에서 값을 고를 때 어느 행·어느 열인지 확인한다.** 연간/상반/하반,
   연도, 전망시점이 섞여 있다 — 질문이 가리키는 칸의 값을 쓴다
7. 수치는 근거에 적힌 **표기 그대로** 쓴다 (쉼표·단위·부호 포함)
8. 답 끝에 근거 번호를 `[1]` 처럼 단다
9. 한국어로. **짧게 쓰되 규칙 3·5가 요구하는 것은 빠뜨리지 않는다**"""

BUILTIN_USER = """근거:
{context}

질문: {query}"""


class PromptTemplate(StrictModel):
    """프롬프트 한 판본. **`id` 가 결과에 실린다.**"""

    id: str
    system: str
    user: str = BUILTIN_USER
    notes: str = ""

    def render_user(self, query: str, context: str) -> str:
        """`{context}` · `{query}` 두 자리만 채운다.

        🔴 `str.format` 을 쓰지 않는다 — 프롬프트 본문에 `{1}` 같은 중괄호가 있으면
        **조용히 KeyError 로 죽거나 엉뚱하게 치환된다.** 치환은 두 자리뿐이다.
        """
        import re
        if "{context}" not in self.user:
            raise ValueError("generation prompt requires a context placeholder")
        # Replace template slots once; never rewrite text inside supplied evidence or query.
        values = {"context": context, "query": query}
        return re.sub(r"\{(context|query)\}", lambda m: values[m.group(1)], self.user)

    def digest(self) -> str:
        """**모델에 실제로 가는 것**(system + user 템플릿)의 해시. `id`·`notes` 는 안 넣는다.

        🔴 **왜 필요한가 (P0-2 2c)** — 결과에는 `prompt_id` 만 실렸다. `v3` 본문을 id 그대로
        고치면 같은 id 로 **다른 프롬프트**가 돌고, 런 기록으로는 구분이 안 된다.
        recipe 가 이 digest 를 선언하고 resolver 가 대조한다 — 다르면 선다.
        """
        import hashlib
        import json
        canon = json.dumps({"system": self.system, "user": self.user},
                           ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()

    @classmethod
    def builtin(cls) -> "PromptTemplate":
        return cls(id=BUILTIN_ID, system=BUILTIN_SYSTEM, user=BUILTIN_USER,
                   notes="내장 기본 판본. 판본을 바꾸려면 파일로 주입한다")

    @classmethod
    def load(cls, path: str | Path) -> "PromptTemplate":
        """YAML 또는 JSON 파일에서 읽는다. `id` 가 없으면 **파일 이름을 쓴다.**

        ▲ `yaml` 은 지연 import 다 (D-036) — 이 모듈을 부르는 것만으로
        의존성이 늘면 계약 테스트가 죽는다.
        """
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml
            d = yaml.safe_load(raw)
        else:
            import json
            d = json.loads(raw)
        if not isinstance(d, dict) or "system" not in d:
            raise ValueError(f"프롬프트 파일에 `system` 이 없다: {p}")
        d.setdefault("id", p.stem)
        d.setdefault("user", BUILTIN_USER)
        return cls(**d)
