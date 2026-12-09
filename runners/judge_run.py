"""LLM judge — **judge 를 먼저 재고, 그다음에 judge 로 잰다.**

```
./run.sh judge --model databricks-claude-sonnet-5
```

🔴 **왜 judge 를 먼저 재나** — study-rag 실측에서 외부 LLM 리뷰 정확도가 **59%** 였다(D-026).
안 재고 쓰면 그 점수를 못 믿는다. 다행히 **규칙 채점이 라벨을 공짜로 만들어준다**
(`answer_score.py`) — `✅정답`·`🔴오답`·`🔴과잉기권` 은 숫자 대조라 결정적이다.
그 라벨에 judge 를 대조해 **일치율**을 먼저 낸다.

🔴 **생성기와 다른 모델을 쓴다.** 자기 답을 자기가 채점하면 점수가 부풀려진다
(`rag/generators/__init__.py` 계약). 런 기록에 두 모델을 다 남긴다.

▲ **`▲부분` 은 대조에서 뺀다** — 규칙이 "부분" 이라고 한 것을 judge 가 통과로 볼지
실패로 볼지는 **기준의 문제지 정확도의 문제가 아니다.** 섞으면 일치율이 오염된다.
"""
from __future__ import annotations

import argparse
import hashlib
import collections
import configparser
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag.evaluation import load_selected_golden                                    # noqa: E402
from golden_selection import (add_golden_selection_args,          # noqa: E402
                              golden_selection_from_args)

SYSTEM = """너는 RAG 답변을 채점한다. 기준을 그대로 적용하고, 관대하게 보지 않는다.

- 기준에 적힌 값과 다르면 **실패**다. 근사치·범위로 얼버무려도 실패다
- 기준이 지목한 오답 후보를 답했으면 **실패**다
- 답이 없는 것이 정답인 문항에서 값을 지어냈으면 **실패**다
- 형식·길이·말투는 보지 않는다. **내용만** 본다

반드시 아래 JSON 한 개만 출력한다:
{"verdict": "pass" | "fail", "why": "한 문장"}"""

USER = """질문: {q}

정답: {expected}

채점 기준: {criteria}

채점할 답변: {answer}"""


def content_text(msg: dict) -> str:
    """응답 본문을 문자열로. **`content` 가 리스트로 오는 모델이 있다.**

    🔴 `[실측 2026-09-15]` 추론형 모델은 `content` 를
    `[{"type":"reasoning","summary":[...]}, {"type":"text","text":"..."}]` 로 준다.
    문자열로 가정하면 `AttributeError: 'list' object has no attribute 'find'` 로 죽는다.
    **텍스트 조각만 이어붙이고 추론 블록은 버린다** — 판정은 최종 답에만 있다.
    """
    c = msg.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for b in c:
            if not isinstance(b, dict):
                parts.append(str(b)); continue
            if b.get("type") == "text" and b.get("text"):
                parts.append(b["text"])
            elif b.get("text"):
                parts.append(b["text"])
        return "\n".join(parts)
    return str(c)


def auth(profile: str | None = None) -> tuple[str, str]:
    """🔴 **프로필 기본값을 박지 않는다** `[2026-09-18]` — 앞 판은 특정 코퍼스의
    워크스페이스 프로필 이름이 박혀 있었다. 배포본을 받는 사람에겐 없는 프로필이고,
    이름 자체가 그 코퍼스를 지목한다(반출).
    표준 우선순위: 인자 → `DATABRICKS_CONFIG_PROFILE` → `DEFAULT`.
    """
    profile = profile or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"
    c = configparser.ConfigParser(); c.read(Path.home() / ".databrickscfg")
    if profile not in c:
        # 조용히 KeyError 를 내지 않는다 — 무엇이 없는지 말한다
        raise SystemExit(f"  ✗ ~/.databrickscfg 에 [{profile}] 이 없다 — "
                         f"DATABRICKS_CONFIG_PROFILE 로 지정한다")
    return c[profile]["host"].rstrip("/"), c[profile]["token"]


# 🔴 **모델마다 받는 인자가 다르다.** `[실측 2026-09-15]`
#   `us.anthropic.claude-sonnet-5` → `BAD_REQUEST: Model ... does not support the
#    temperature parameter.` 로 **400 전건 실패**했다.
# 모델 카드를 믿지 않는 이 프로젝트 규칙이 서빙 파라미터에도 걸린다 — **직접 재서 안다.**
NO_TEMPERATURE = ("claude",)          # 이름에 이게 들어가면 temperature 를 안 보낸다


def ask(model: str, q: str, expected: str, criteria: str, answer: str,
        max_tokens: int = 250, *, governance=None) -> dict:
    """🔴 **`max_tokens` 는 인자다** (C-16 · `[09-22 실측]`) — 250 고정이던 때
    `databricks-gpt-oss-120b` 가 **추론에 토큰을 먼저 써서** 판정 JSON 이 잘렸고
    20건 중 13건이 `JSON 없음` 으로 떨어졌다. **judge 품질이 아니라 계측기 절단이다.**
    기본값은 250 으로 둔다 — 기존 런과의 비교를 바꾸지 않는다."""
    from rag.guards.transport import EgressDenied, require_external, serving_url, open_external
    gate = require_external(governance, destination="external_llm:judge", query=q,
                            context=[("expected", expected), ("criteria", criteria), ("answer", answer)])
    host, token = auth()
    payload = {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": USER.format(
                         q=q, expected=expected, criteria=criteria or "(없음)", answer=answer)}],
        "max_tokens": max_tokens}
    if not any(k in model for k in NO_TEMPERATURE):
        payload["temperature"] = 0
    body = json.dumps(payload).encode()
    req = urllib.request.Request(serving_url(host, model), data=body,
                                 headers={"Authorization": f"Bearer {token}",
                                          "Content-Type": "application/json"})
    try:
        with open_external(req, timeout=180) as r:
            txt = content_text((json.load(r).get("choices") or [{}])[0].get("message", {}))
    except EgressDenied:
        raise
    except urllib.error.HTTPError as e:
        # 🔴 **본문을 읽는다.** 첫 판이 `HTTP 400` 만 찍어서 원인(temperature 미지원)을
        # 찾는 데 한 번 더 돌려야 했다. 에러는 요약하지 말고 그대로 보여준다
        return {"verdict": "error", "why": f"HTTP {e.code}"}
    except Exception as e:                                               # noqa: BLE001
        return {"verdict": "error", "why": f"{type(e).__name__}: judge transport failed"}
    # 🔴 JSON 을 못 뽑으면 **오류로 남긴다.** 조용히 fail 로 떨어뜨리면 judge 고장이
    # 낮은 점수로 보이고, 그건 시스템 탓으로 오진된다
    s, e2 = txt.find("{"), txt.rfind("}")
    if s < 0 or e2 < 0:
        return {"verdict": "error", "why": "JSON 없음"}
    try:
        d = json.loads(txt[s:e2 + 1])
    except Exception:                                                    # noqa: BLE001
        return {"verdict": "error", "why": "JSON 파싱 실패"}
    return {"verdict": d.get("verdict", "error"), "why": d.get("why", ""),
            "egress": {"verdict": gate.verdict.value, **gate.stats}}


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM judge — 먼저 judge 를 잰다")
    ap.add_argument("--model", default="databricks-claude-sonnet-5")
    ap.add_argument("--answers", default="runs/runs.answer.jsonl")
    ap.add_argument("--rule", default="runs/runs.ascore.jsonl")
    # 🔴 `answer_run`·`answer_score` 와 **같은 병**이다 `[09-21 실측]` — 골든셋 경로가
    # 앞 코퍼스 이름으로 박혀 있고 `min_status` 가 `reviewed` 고정이라 **0건**이 된다.
    # 이 kit 에서 **세 번째**다. 러너 전수 점검이 필요하다
    add_golden_selection_args(ap)
    ap.add_argument("--out", default="runs/runs.judge.jsonl")
    # 🔴 추론형 judge 는 판정 전에 토큰을 쓴다 — 250 이면 JSON 이 잘린다 (C-16)
    ap.add_argument("--max-tokens", type=int, default=250,
                    help="judge 응답 상한. 추론형 모델은 2048 이상이 필요하다")
    # 🔴 judge 구성은 recipe 밖 — `EvaluationConfig` 로 선언하고 따로 해시한다. 주면 --model/--max-tokens 를 덮는다
    ap.add_argument("--eval-config", default=None, help="corpus/evaluation.yaml — judge 구성 선언(recipe 와 별도 해시)")
    ap.add_argument("--egress-governance", required=True, help="explicit Governance JSON for judge inputs")
    a = ap.parse_args()
    from rag.guards.transport import load_governance, require_external
    governance = load_governance(a.egress_governance)
    require_external(governance, destination="external_llm:judge")
    eval_cfg = None
    prompt_digest = "sha256:" + hashlib.sha256((SYSTEM + USER).encode("utf-8")).hexdigest()
    if a.eval_config:
        from rag.evaluation.config import EvaluationConfig
        eval_cfg = EvaluationConfig.load(ROOT / a.eval_config)
        a.model, a.max_tokens = eval_cfg.judge_model, eval_cfg.judge_max_tokens
        if eval_cfg.judge_prompt_digest and eval_cfg.judge_prompt_digest != prompt_digest:
            print(f"🔴 judge 프롬프트가 선언과 다르다 — 선언 {eval_cfg.judge_prompt_digest[:19]} ≠ 실제 {prompt_digest[:19]}")
            sys.exit(1)

    cases = {c.case_id: c for c in
             load_selected_golden(golden_selection_from_args(a)).cases}
    ans = {}
    for l in (ROOT / a.answers).read_text().splitlines():
        if l.strip():
            r = json.loads(l); ans[r["case_id"]] = r
    rule = {}
    for l in (ROOT / a.rule).read_text().splitlines():
        if l.strip():
            r = json.loads(l); rule[r["case_id"]] = r

    gen_models = {r.get("model") for r in ans.values()}
    if a.model in gen_models:
        print(f"🔴 judge 와 생성기가 같은 모델이다 ({a.model}) — 다른 것을 쓴다"); sys.exit(1)
    print(f"■ 생성 {sorted(gen_models)} → judge {a.model}\n")

    # 규칙이 **명확히** 판정한 것만 대조 대상 (부분·미판정 제외)
    CLEAR = {"✅정답": "pass", "🔴오답": "fail", "🔴과잉기권": "fail",
             "✅기권정답": "pass", "🔴기권실패": "fail"}
    out, agree, total, conf = [], 0, 0, collections.Counter()
    print(f"{'case':6}{'규칙':12}{'judge':8}{'대조':6} why")
    print("-" * 100)
    for cid, r in ans.items():
        c = cases.get(cid); rv = rule.get(cid, {}).get("verdict", "")
        if not c:
            continue
        j = ask(a.model, c.query, c.expected_answer or "", c.judge_criteria or "", r["answer"],
                max_tokens=a.max_tokens, governance=governance)
        mark = ""
        if rv in CLEAR and j["verdict"] in ("pass", "fail"):
            total += 1
            ok = CLEAR[rv] == j["verdict"]
            agree += ok
            mark = "✅일치" if ok else "🔴불일치"
            conf[(CLEAR[rv], j["verdict"])] += 1
        print(f"{cid:6}{rv:12}{j['verdict']:8}{mark:6} {j['why'][:56]}")
        out.append({"case_id": cid, "rule": rv, **j})

    print(f"\n■ **judge 정확도 — 규칙이 명확히 판정한 {total}건 중 {agree}건 일치 "
          f"= {agree/total*100:.0f}%**" if total else "\n■ 대조 대상 없음")
    print(f"   혼동: {dict(conf)}   (규칙, judge) 쌍")
    print(f"   ▲ **규칙을 정답으로 본 값이다.** 규칙도 틀릴 수 있다 — 불일치 건은 사람이 본다")
    (ROOT / a.out).write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    # 사이드카 — 어떤 잣대로 쟀나. `_evaluation.evaluation_hash` 가 같아야 두 judge 런을 비교한다
    (ROOT / (a.out + ".spec.json")).write_text(json.dumps(
        {"_judge_model": a.model, "_max_tokens": a.max_tokens, "_judge_prompt_digest": prompt_digest,
         "_evaluation": eval_cfg.to_artifact() if eval_cfg else None,
         "_answers": a.answers, "_cases": len(out)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {a.out}  (+ .spec.json)")


if __name__ == "__main__":
    main()
