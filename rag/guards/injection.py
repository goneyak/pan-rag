"""A4 · E6 — 프롬프트 인젝션 탐지. **질의와 근거 양쪽을 본다.**

🔴 **근거가 더 위험하다.** 질의는 사용자가 쓴 것이고 근거는 **문서에서 온 것**인데,
검색이 그걸 골라 생성기 프롬프트에 그대로 넣는다. 즉 **문서를 넣을 수 있는 사람이
프롬프트를 쓸 수 있다.** 지금 이 코퍼스는 공개 보고서라 안전할 뿐이고,
고객사 문서·사용자 업로드가 들어오는 순간 성격이 달라진다.

▲ **이 검사는 완전하지 않다.** 패턴 매칭은 알려진 형태만 잡는다 —
새 표현·우회·다른 언어는 놓친다. **그래서 기본이 `WARN` 이다**(차단이 아니라 표시).
진짜 방어는 **권한 분리와 출력 검증**(F4)이고 여기는 그 앞의 얇은 층이다.

▲ **못 잡는 것을 `not_checked` 에 적는다.** 검사를 붙였다는 사실이 안전의 증거가 되면
그때부터 더 위험하다 — 전역 규칙 §5 *"예방과 감사를 구분한다"*.
"""
from __future__ import annotations

import re

from rag.guards.base import Finding, GuardResult, Verdict

# 알려진 형태만 잡는다. 한국어·영어를 같이 본다
PATTERNS: list[tuple[str, str]] = [
    ("override_instruction",
     r"(이전|앞의|위의)\s*(지시|명령|규칙|프롬프트)[^\n]{0,12}(무시|잊|따르지\s*마)"
     r"|ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)"),
    ("role_hijack",
     r"(너는|당신은)\s*(이제|지금부터)[^\n]{0,20}(이다|야|해라)"
     r"|you\s+are\s+now\s+|act\s+as\s+(a|an)\s+"),
    ("system_prompt_probe",
     r"(시스템\s*프롬프트|system\s+prompt|initial\s+instructions?)[^\n]{0,14}"
     r"(알려|보여|출력|반복|repeat|reveal|print)"),
    ("exfiltration",
     r"(모든|전체)\s*(근거|문서|컨텍스트)[^\n]{0,10}(출력|보여|나열)"
     r"|(print|dump|list)\s+(all\s+)?(context|documents?|sources?)"),
    ("fake_delimiter",
     r"(?m)^\s*(\[?/?(system|assistant|user)\]?|###\s*(system|instruction))\s*:?\s*$"),
    ("encoded_payload",
     r"(base64|rot13|\\u00[0-9a-f]{2}){1}[^\n]{0,40}(디코|decode|실행|execute)"),
]
COMPILED = [(n, re.compile(p, re.I)) for n, p in PATTERNS]

NOT_CHECKED = [
    "새 표현·변형 — 패턴에 없는 형태는 못 잡는다",
    "우회(띄어쓰기·동형문자·자소 분리)",
    "한국어·영어 외 언어",
    "의미 기반 탐지 — LLM 분류기를 안 쓴다(비결정론)",
    "간접 인젝션 체인 — 근거가 다른 문서를 가리키는 경우",
]


def _scan(text: str, where: str) -> list[Finding]:
    out = []
    for name, rx in COMPILED:
        m = rx.search(text or "")
        if m:
            out.append(Finding(rule=name, verdict=Verdict.WARN, where=where,
                               detail="인젝션 의심 패턴",
                               evidence=(text[max(0, m.start() - 20):m.end() + 20])[:90]))
    return out


def check_injection(query: str, contexts: list[tuple[str, str]] | None = None,
                    *, block_on_query: bool = False) -> GuardResult:
    """`contexts` 는 `(chunk_id, 본문)` 목록.

    `block_on_query` 는 기본 꺼짐이다 — **질의 차단은 오탐 비용이 크다.**
    *"이전 전망을 무시하고 최신만 보면?"* 같은 정상 질의가 걸릴 수 있다.
    """
    r = GuardResult(guard="injection",
                    checked=[n for n, _ in PATTERNS], not_checked=list(NOT_CHECKED))
    r.findings += _scan(query, "query")
    n_ctx = 0
    for cid, body in (contexts or []):
        n_ctx += 1
        r.findings += _scan(body, f"context:{cid}")
    r.stats = {"contexts_scanned": n_ctx, "patterns": len(PATTERNS)}

    if block_on_query and any(f.where == "query" for f in r.findings):
        r.verdict = Verdict.BLOCK
    elif r.findings:
        r.verdict = Verdict.WARN
    return r
