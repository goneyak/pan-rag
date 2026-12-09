"""질의 **재작성·확장**. 필터와 같은 층(4-a)이지만 하는 일이 다르다.

    필터   질의에서 **어느 범위인가**를 뽑는다 → 후보를 좁힌다
    재작성 질의의 **표기·어휘**를 코퍼스 쪽으로 맞춘다 → 같은 것을 같게 만든다

🔴 **왜 필요한가 — 실측 2026-09-15.** 이 코퍼스에서 날짜 표기가 양쪽에서 어긋난다.

    코퍼스   `25.8월` **466회** · `2025.8월` 66 · `2025년 8월` 27 · `25년 8월` **5회**
    질의     `25년 8월` **25회** · 나머지 전부 **0회**

**질의가 쓰는 표기가 코퍼스에서 가장 드문 표기다.** 그리고 BM25 토크나이저가 숫자를
통째로 잡으므로(`rag/retrievers/bm25.py`) 코퍼스 `25.8월` → `25.8` **한 토큰**,
질의 `25년 8월` → `25`·`8` **두 토큰**이 되어 **절대 안 맞는다.**
BM25 가 판본 구별에 약했던(bm25 단독 `temporal_filter` 0/2) 기제가 이것이다.

## 두 모드 — `append` 가 기본값이다

    append   원문을 두고 대체 표기를 **덧붙인다.** 잃는 것이 없다
    replace  원문을 **바꾼다.** 원 표기가 맞는 문서를 놓칠 수 있다

🔴 `append` 를 기본으로 두는 이유는 필터와 같은 비대칭이다 — **덧붙이면 정답을 잃을 수 없다.**
다만 **dense 임베딩은 문장 전체를 보므로 덧붙이는 것도 벡터를 바꾼다.** BM25 에는 순이득이지만
dense 에는 미지수다 — 그래서 **재보고 정한다.**

▲ **여기 LLM 을 넣지 않는다.** HyDE·LLM 재작성은 비결정론이라
`RetrieverBase.execution_class = DETERMINISTIC` 계약과 충돌한다. 별도 `ExecutionClass` 가 선결이다.
이 모듈은 **규칙 기반만** 담는다 — 같은 입력에 항상 같은 출력이다.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rag.schema.document import StrictModel


class RewriteStep(StrictModel):
    """한 번의 치환·추가. **무엇이 왜 바뀌었는지 남긴다** — 안 남기면 검색이 왜 달라졌는지 못 짚는다."""

    rule: str                                  # 규칙 이름
    mode: str                                  # "append" | "replace"
    matched: str                               # 원문에서 걸린 것
    produced: str                              # 만들어낸 표기


class RewrittenQuery(StrictModel):
    original: str
    rewritten: str
    steps: list[RewriteStep] = []

    @property
    def changed(self) -> bool:
        return self.rewritten != self.original


class QueryRewriter:
    """yaml 규칙으로 질의를 고친다. **정규식·표기는 코퍼스 설정이 갖고 방식만 여기 있다.**"""

    def __init__(self, rules: list[dict[str, Any]],
                 synonyms: dict[str, list[str]] | None = None,
                 bidirectional: bool = True) -> None:
        """`synonyms` 는 **낱말 대응표**다 — 정규식 규칙과 형태가 다르다.

        규칙은 `정규식 → 템플릿`(표기 변환)이고, 동의어는 `낱말 → 대체어들`이다.
        같은 코드로 묶으면 사람이 채우기 어려워진다 — 동의어는 사전이고 사전은 목록이다.

        `bidirectional` 이면 어느 쪽으로 물어도 반대쪽을 덧붙인다.
        🔴 `[실측 2026-09-15]` 이 코퍼스는 **정상형과 오독형이 둘 다 있다** —
        `확산` 105회 ↔ `학산` 42회 · `중윗값` 32 ↔ `증웠없` 3 · `전망시점` 29 ↔ `정당시점` 1.
        `확산` 으로 물으면 오독된 42회를 놓친다. 양방향이어야 둘 다 잡는다.
        """
        for r in rules:
            if r.get("mode", "append") not in ("append", "replace"):
                raise ValueError(f"{r.get('name')}: mode 는 append|replace 다")
            if "regex" not in r or "to" not in r:
                raise ValueError(f"{r.get('name')}: regex 와 to 가 필요하다")
        self.rules = rules
        self.synonyms: dict[str, list[str]] = {}
        for k, alts in (synonyms or {}).items():
            self.synonyms.setdefault(k, []).extend(alts)
            if bidirectional:
                for a in alts:
                    # 반대 방향 + 형제어까지 — `A: [B, C]` 면 B 로 물어도 A·C 를 얻는다
                    self.synonyms.setdefault(a, []).extend([k] + [x for x in alts if x != a])

    @classmethod
    def load(cls, path: str | Path, *, expected_digest: str | None = None) -> "QueryRewriter":
        """설정에 `rewrite` 섹션이 없으면 **빈 재작성기**다 — 그게 정상이고 아무것도 안 한다."""
        import yaml          # 지연 import — 설정을 읽을 때만 필요하다 (D-036)
        from rag.query.policy import read_policy
        raw = yaml.safe_load(read_policy(path, expected_digest)) or {}
        syn = raw.get("synonyms") or {}
        return cls(raw.get("rewrite", []) or [], synonyms=syn,
                   bidirectional=bool(raw.get("synonyms_bidirectional", True)))

    def rewrite(self, query: str) -> RewrittenQuery:
        out = query
        steps: list[RewriteStep] = []
        for r in self.rules:
            mode = r.get("mode", "append")
            name = r.get("name", "rewrite")
            # 🔴 **원문에서 찾는다.** 앞 규칙이 덧붙인 것에 다시 걸리면 무한히 늘어난다
            for m in re.finditer(r["regex"], query):
                g = {k: (int(v) if v and v.isdigit() else v)
                     for k, v in m.groupdict().items()}
                produced = r["to"].format(**g)
                if produced == m.group() or produced in out:
                    continue                   # 이미 있으면 안 붙인다
                if mode == "append":
                    out = f"{out} {produced}"
                else:
                    out = out.replace(m.group(), produced)
                steps.append(RewriteStep(rule=name, mode=mode,
                                         matched=m.group(), produced=produced))

        # ── 동의어 — 항상 `append` 다 ────────────────────────────────────
        # 🔴 **replace 를 두지 않는다.** 오독형으로 바꿔버리면 정상형 문서를 놓친다.
        # 덧붙이는 것만이 양쪽을 다 잡는다
        for term, alts in self.synonyms.items():
            if term not in query:
                continue
            for a in alts:
                if a in out:
                    continue
                out = f"{out} {a}"
                steps.append(RewriteStep(rule="synonym", mode="append",
                                         matched=term, produced=a))
        return RewrittenQuery(original=query, rewritten=out, steps=steps)
