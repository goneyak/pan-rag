"""이름 → 클래스 표. **"무엇이 있나" 의 정본.**

실험 Spec 은 부품을 문자열로 가리킨다 (`chain: [pypdf, deepdoc]`).
그 문자열이 무엇으로 해결되는지는 한 곳에만 있어야 한다 — 안 그러면
"Spec 에 썼는데 안 돈다" 를 코드 전체에서 찾게 된다.

부품은 **자기 모듈이 import 될 때** `@register(kind, name)` 으로 여기 등록된다 (`rag/<kind>s/__init__.py` 가 부수효과로 부른다).
지금 무엇이 등록됐는지는 `available()` 이 말한다 — 이 주석에 목록을 적지 않는다(낡는다).

`--dry-run` 은 이 표를 봐서 "선언된 부품이 실제로 존재하나" 를 판정한다.
지금은 표가 비어서 그 판정이 "구현 없음" 으로 나오는 것이 정상이다.
"""

from __future__ import annotations

from typing import Any, Callable

# 종류별로 가른다. 같은 이름이 다른 종류에 있을 수 있다 (예: "table" 청커와 "table" 레인)
# 축마다 하나씩. **경계 출처(section_source)가 청커와 별개인 이유는 D-017** —
# 어디서 경계를 얻었는지가 실험 변수라서 갈아끼울 수 있어야 한다
_KINDS = ("profiler", "parser", "section_source", "normalizer", "chunker", "refiner", "enricher",
          "eligibility", "embedder", "index", "retriever",
          "reranker", "context_builder", "generator", "evaluator")

_REGISTRY: dict[str, dict[str, Any]] = {k: {} for k in _KINDS}


def register(kind: str, name: str) -> Callable[[Any], Any]:
    """데코레이터. 부품이 자기를 등록한다.

    같은 (kind, name) 을 두 번 등록하면 터진다 — 조용히 덮으면 어느 구현이 돌았는지
    모르게 되고, 그건 실험 결과를 해석할 수 없게 만든다.
    """
    if kind not in _REGISTRY:
        raise KeyError(f"모르는 종류: {kind} (가능: {', '.join(_KINDS)})")

    def _wrap(obj: Any) -> Any:
        if name in _REGISTRY[kind]:
            raise KeyError(f"{kind}/{name} 이 이미 등록돼 있다 — 조용히 덮지 않는다")
        _REGISTRY[kind][name] = obj
        return obj

    return _wrap


def get(kind: str, name: str) -> Any:
    """이름을 클래스로. 없으면 **무엇이 있는지 같이** 알려준다."""
    if kind not in _REGISTRY:
        raise KeyError(f"모르는 종류: {kind}")
    if name not in _REGISTRY[kind]:
        have = ", ".join(sorted(_REGISTRY[kind])) or "(없음 — 아직 구현 전이다)"
        raise KeyError(f"{kind}/{name} 이 없다. 등록된 것: {have}")
    return _REGISTRY[kind][name]


def parser_for_id(parser_id: str):
    """`ParsedArtifact.parser_id`(예: `databricks/ai_parse_document`) → 등록된 파서 **클래스**. 없으면 `None`.

    🔴 registry 이름(`databricks`·`databricks_json`)과 `parser_id` 는 **다른 축**이다 — 이름은 조립용, id 는
    파싱본이 든 계보다. 파싱본을 보고 어댑터를 찾는 쪽(정규화 층의 frame 복원 · 판 대조)은 이걸 쓴다.
    비어 있으면 내장 부품을 올린다 — `load_builtins()` 없이 부른 경로(테스트·로더)에서도 같은 답을 내야 한다.
    """
    if not _REGISTRY["parser"]:
        load_builtins()
    for cls in _REGISTRY["parser"].values():
        if getattr(cls, "parser_id", None) == parser_id:
            return cls
    return None


def available(kind: str | None = None) -> dict[str, list[str]]:
    """등록 현황. `--dry-run` 이 이걸로 "구현 있음/없음" 을 판정한다."""
    if kind is not None:
        return {kind: sorted(_REGISTRY[kind])}
    return {k: sorted(v) for k, v in _REGISTRY.items()}


# ── 내장 구현 적재 ───────────────────────────────────────────────────────
# registry 는 **데코레이터가 도는 순간에만** 채워진다. 즉 구현 모듈을 import 하기 전에는
# 빈 표다. 그 상태로 `available()` 을 믿으면 **dry-run 이 "전부 미구현" 이라고 거짓말한다**
# (실제로 그랬다 — 2026-09-14). 그래서 "무엇이 있나" 를 묻는 쪽이 이걸 먼저 부른다.
_BUILTIN_MODULES = (
    "rag.profilers",         # profiler — 파싱 전에 문서를 잰다 (pypdf 없으면 적재 실패로 남는다)
    "rag.parsers",           # parser — 의존성 0 인 것부터. 무거운 파서는 여기 넣지 않는다
    "rag.structure",         # section_source — **포맷을 모르는 것부터**. 의존성 0
    "rag.structure.pdf",     # section_source — PDF 북마크 (pypdf 필요)
    "rag.chunkers",          # chunker
    "rag.refiners",          # refiner (D-020)
    "rag.representations",   # enricher · eligibility — 표현 sidecar (RUNBOOK §3)
    "rag.embedders",         # embedder
    "rag.indexes",           # index — 층 8 색인 어댑터 (audit C3 · 2026-09-21)
    "rag.retrievers",        # retriever
    "rag.rerankers",         # reranker — 무거운 의존성은 어댑터가 **지연 import** 한다
    "rag.context",           # context_builder — 층 10. **검색된 것과 LLM 입력은 같지 않다**
    "rag.evaluators",        # evaluator — 층 11-b. 답변 채점 (C-17 · P1·P2 규약)
    "rag.generators",        # generator
    # 새 구현 패키지를 만들면 여기 한 줄 는다. **빠뜨리면 조용히 안 보인다**
    # 🔴 **실제로 빠뜨렸다** `[실측 2026-09-18]` — `rerankers`·`generators` 가 없어서
    # `parts` 가 **"부품 0"** 으로 찍었고, 그걸 보고 *"설치가 안 됐다"* 고 오진했다.
    # 실제로는 코드도 등록도 멀쩡했고 **여기 두 줄이 없었을 뿐**이다.
    # ⇒ `test_registry_builtins.py` 가 이제 누락을 잡는다
)

_loaded = False
#: 의존성이 없어 못 올린 것. **조용히 넘기지 않고 보고한다**
unavailable: dict[str, str] = {}


def load_builtins() -> dict[str, str]:
    """내장 구현을 적재한다. 여러 번 불러도 안전하다.

    **의존성이 없는 부품 때문에 전체가 죽으면 안 된다** — 그러면 dry-run 이
    "설정을 검증한다" 는 일 자체를 못 한다. 못 올린 것은 `unavailable` 에 사유와 함께 남고,
    `available()` 에 안 나타난다. 그 차이가 "미구현" 과 "설치 안 됨" 을 가른다.
    """
    global _loaded
    if _loaded:
        return unavailable
    import importlib
    for mod in _BUILTIN_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            unavailable[mod] = str(e)
    _loaded = True
    return unavailable
