"""결합 스캐너 — **이 코드가 이 코퍼스에만 도는 자리를 전수로 훑는다.**

    ./run.sh coupling [--kind <종류>] [--show 3]

🔴 **AST 로 읽는다. 정규식이 아니다.** 주석과 docstring 에는 결합을 *설명하는* 문장이
많다 — 그걸 결합으로 세면 **거짓 수**가 나오고, 진단 도구가 거짓 수를 내면 없느니만 못하다
(부품판·표 감사에서 세 번 겪었다). 실제 **코드에 있는 리터럴과 import** 만 센다.

▲ **못 잡는 것**: 코퍼스에서 유래한 **숫자 기본값**(`candidate_k=40` 등). 값만 보면
그게 근거 있는 상수인지 코퍼스 유래인지 구분할 수 없다 — **읽어야 안다.**
그래서 이 스캔은 **우선순위를 정하는 데까지**다. 판정은 사람이 한다.
"""
from __future__ import annotations

import argparse
import ast
import re
from collections import Counter, defaultdict
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

# ── 무엇을 결합으로 보나 ────────────────────────────────────────────────
EDITION = re.compile(r"^\d{4}-\d{2}$")                    # 판본 리터럴 "2026-08"
PATHY = {"observed", "source", "lab", "corpus.example"}   # 이 프로젝트에 없거나 예시인 폴더
FORMATY = re.compile(r"\.pdf$|^pdf|pdf$", re.I)           # 포맷 전제
AXIS = {"edition"}                                        # 축 이름 전제
# 🔴 **축 호환 계층의 정본은 예외다.** `FacetedModel` 이 `edition` ↔ `facets["edition"]` 을
# 잇는 자리라 리터럴이 여럿 나온다 — 그걸 결합으로 세면 **일반화할수록 결합 수가 는다**
# (실측 2026-09-17: 4 → 9 로 늘었다). 결합을 **푸는** 코드와 **하는** 코드는 다르다
AXIS_HOME = {"rag/schema/document.py"}
# registry 로 갈려야 할 것을 직접 가져오는 자리 — 부품 교체가 막힌다
PART_MODULES = ("rag.retrievers", "rag.rerankers", "rag.embedders",
                "rag.generators", "rag.chunkers.strategies", "rag.parsers")

KINDS = ("판본", "경로", "포맷", "축이름", "부품직결", "포맷·유지", "부품·유지")

#: 계약·데이터 타입만 담는 모듈 이름(마지막 마디) — 여기서 import 하는 것은 부품 교체와 무관하다
CONTRACT_MODULES = {"base", "capability", "prompts"}

#: 🔴 **구체 부품을 알아도 되는 자리** — `파일 → 이유` (부품직결 정리 · 2026-09-29). 기준은
#: "concrete component knowledge exists only at composition boundaries". 여기 없는 파일의 직접 import 는 "부품직결" 로 남는다
COMPONENT_KEPT: dict[str, str] = {
    "runners/wiring.py": "LEGITIMATE — composition root. embedder 는 모델 이름 규칙(flag:·/·그 외), retriever 는 체인 조립, 여기서만 고른다",
    "runners/embed_run.py": "LEGITIMATE — 벡터 캐시(CachedEmbedder·VectorCache)는 교체 축이 아닌 런타임 인프라 래핑",
    "rag/indexes/memory.py": "LEGITIMATE — MemoryDenseIndex 가 DenseExactRetriever 에 검색을 위임한다(검색을 두 번 구현하지 않는다)",
}

#: 🔴 **포맷 히트 중 검토를 마친 것** — `(파일, 리터럴) → 왜 결합이 아닌가` (포맷 결합 정리 · 2026-09-29).
#: LEGITIMATE(그 포맷이어야 하는 코드) · ADAPTER(경계 코드) · ENUM(여러 포맷을 열거하는 값) · DEPS(의존성 이름).
#: 여기 적힌 것은 "포맷" 대신 "포맷·유지" 로 찍힌다 — **이유 없는 유지는 없다.** 새 히트는 그대로 "포맷" 으로
#: 남아 눈에 띈다. 코드가 바뀌어 리터럴이 사라지면 이 표의 줄도 지운다(낡은 면제는 거짓 안심이다)
FORMAT_KEPT: dict[tuple[str, str], str] = {
    ("runners/golden_review.py", ".pdf"): "LEGITIMATE — PDF 쪽을 JPG 로 렌더하는 검토 도구 · 텍스트 발췌는 PDF 외 원본용. 이 파일은 사본(재복사 금지)",
    ("runners/parse.py", ".pdf"): "ENUM — 확장자→MIME 표의 한 항목 (md·html·pptx·docx·xlsx 와 나란히)",
    ("runners/parse.py", "application/pdf"): "ENUM — 확장자→MIME 표의 한 항목",
    ("rag/contract/validate.py", "*.pdf"): "ENUM — vendor 폴더 스캔 확장자 목록의 한 항목 (json·md·docx·pptx·xlsx 와 나란히)",
    ("rag/parsers/databricks.py", ".pdf"): "ADAPTER — 이 파서가 맡는 입력 확장자 목록. 어댑터가 자기 포맷을 아는 것은 일이다",
    ("rag/profilers/__init__.py", "rag.profilers.pdf"): "ADAPTER — PDF 프로파일러 모듈 등록(적재 실패 사유 기록용 이름)",
    ("rag/registry.py", "rag.structure.pdf"): "ADAPTER — PDF 북마크 section_source 모듈 등록(_BUILTIN_MODULES)",
    ("rag/schema/document.py", "pdf_meta"): "ENUM — EditionSource 의 출처 값 하나(filename·body·manual 과 나란히). P-066: 호환용, 스키마 밖 사용 0",
    ("rag/structure/base.py", "pdf_outline"): "ENUM — StructureOrigin 의 값 하나(heading_pattern·doc_style·ppt_layout 과 나란히)",
    ("runners/exp_run.py", "pypdf"): "DEPS — uv --with 의존성 이름(profiler·structure.pdf 가 쓴다)",
    ("runners/misread_audit.py", ".pdf"): "LEGITIMATE — 이 게이트는 원본 PDF 텍스트층을 대조군으로 쓴다. PDF 아니면 '판정 불가' 로 건너뛴다(0 이 아니다)",
    ("runners/parts.py", "pymupdf"): "DEPS — import 이름→배포 이름 표(fitz→pymupdf)",
    ("rag/parsers/dbx_json.py", ".pdf"): "ADAPTER — ai_parse 에 넣은 원본 확장자로 좌표 frame 을 복원한다(2026-09-29 build.py 에서 여기로 옮김)",
}


def docstring_nodes(tree: ast.AST) -> set[int]:
    """docstring 은 **설명이지 결합이 아니다.** id 로 제외한다."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                out.add(id(body[0].value))
    return out


def own_package(path: Path) -> str:
    """이 파일이 속한 패키지 경로. `rag/embedders/flag.py` → `rag.embedders`."""
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts[:-1] if parts and parts[-1] != rel.parts[-2:][0] else parts)


def scan(path: Path) -> list[tuple[str, int, str]]:
    """`(종류, 줄, 무엇)` 목록."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []
    skip = docstring_nodes(tree)
    # 🔴 **자기 패키지 재수출은 결합이 아니다** — `rag/embedders/__init__.py` 가
    # `from rag.embedders.flag import FlagEmbedder` 하는 것은 정상이다.
    # 안 거르면 `embedders` 14건 같은 **거짓 수**가 나온다 (실측 2026-09-17)
    here = ".".join(path.relative_to(ROOT).with_suffix("").parts[:-1])
    # 🔴 **포맷 어댑터가 자기 포맷을 아는 것은 결합이 아니다** — 그게 어댑터의 일이다.
    # `profilers/pdf.py` 의 "pdf" 는 정당하고 `schema/document.py` 의 "pdf" 는 결합이다.
    # 안 가르면 어댑터 폴더가 상위를 차지해 **진짜 문제를 가린다** (실측 2026-09-17)
    own_fmt = {q.lower() for q in path.relative_to(ROOT).with_suffix("").parts}
    hits: list[tuple[str, int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            v = node.value.strip()
            if EDITION.match(v):
                hits.append(("판본", node.lineno, v))
            elif v in PATHY or any(v.startswith(f"{p}/") for p in PATHY):
                # 🔴 dict 키로 쓰인 `"source"` 는 폴더가 아니다 — 부모가 dict 면 거른다
                parent_is_key = any(isinstance(n, ast.Dict) and node in n.keys
                                    for n in ast.walk(tree))
                if not parent_is_key:
                    hits.append(("경로", node.lineno, v))
            elif v in AXIS and str(path.relative_to(ROOT)) not in AXIS_HOME:
                hits.append(("축이름", node.lineno, v))
            elif v and FORMATY.search(v) and len(v) < 40:
                fmt = v.lower().lstrip(".").split("_")[0].split("/")[0]
                # 클래스 이름(`PdfProfiler`)은 `__all__` 에 적힌 **이름**이지 포맷 전제가 아니다
                # 파일·폴더 이름에 그 포맷이 **들어 있으면** 어댑터다 (`dbx_json.py` 의 json 도)
                mine = any(fmt and fmt in part for part in own_fmt)
                if not mine and not v[:1].isupper():
                    kept = FORMAT_KEPT.get((str(path.relative_to(ROOT)), v))
                    hits.append(("포맷·유지", node.lineno, f"{v} — {kept}") if kept else ("포맷", node.lineno, v))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == here or node.module.startswith(here + "."):
                continue                                   # 자기 패키지 안 — 정상
            # 계약·데이터 타입 모듈은 부품이 아니다 (`generators.base` 의 ContextChunk·AnswerResult ·
            # `embedders.capability` 의 Representation · `generators.prompts` 의 PromptTemplate) — 실측 오탐 4건 `[2026-09-29]`
            if node.module.split(".")[-1] in CONTRACT_MODULES:
                continue
            if any(node.module == m or node.module.startswith(m + ".") for m in PART_MODULES):
                # 계약(`Base`)과 예외는 부품이 아니다. **갈아 끼우는 것**만 센다
                names = [a.name for a in node.names
                         if a.name[:1].isupper()
                         and not a.name.endswith(("Base", "Error", "Exception", "Artifact"))]
                if names:
                    what = f"{node.module} → {', '.join(names)}"
                    kept = COMPONENT_KEPT.get(str(path.relative_to(ROOT)))
                    hits.append(("부품·유지", node.lineno, f"{what} — {kept}") if kept
                                else ("부품직결", node.lineno, what))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="코퍼스·포맷 결합을 전수로 훑는다")
    ap.add_argument("--kind", choices=KINDS, default=None)
    ap.add_argument("--show", type=int, default=2, help="파일마다 예시를 몇 개까지")
    ap.add_argument("--all", action="store_true", help="0건인 폴더도 보여준다")
    a = ap.parse_args()

    files = [p for p in sorted((ROOT / "rag").rglob("*.py")) + sorted((ROOT / "runners").glob("*.py"))
             if "__pycache__" not in p.parts
             and p.name not in ("coupling.py",)            # 자기 자신은 센다는 게 뜻이 없다
             and "tests" not in p.parts]                   # 테스트는 픽스처로 코퍼스 값을 쓴다

    per_file: dict[Path, list] = {}
    by_kind: Counter = Counter()
    by_dir: defaultdict[str, Counter] = defaultdict(Counter)
    for f in files:
        hits = [h for h in scan(f) if not a.kind or h[0] == a.kind]
        if hits:
            per_file[f] = hits
            for k, _l, _w in hits:
                by_kind[k] += 1
                by_dir[str(f.parent.relative_to(ROOT))][k] += 1

    total = sum(by_kind.values())
    print(f"결합 스캔 — 파일 {len(files)}개 · 걸린 파일 {len(per_file)}개 · 건수 {total}\n")

    print(f"  {'종류':<8}{'건수':>5}   무엇인가")
    print("  " + "─" * 66)
    why = {"판본": "앞 코퍼스 판본이 코드에 박혀 있다",
           "경로": "이 프로젝트에 없거나 예시인 폴더를 가리킨다",
           "포맷": "PDF 를 전제한다 — 다른 포맷에서 안 돈다",
           "축이름": "축을 다르게 부르면 **관문이 조용히 죽는다**",
           "부품직결": "registry 를 안 거친다 — 부품 교체가 막힌다",
           "포맷·유지": "검토 완료 — 어댑터·열거값·의존성 이름. 이유는 `FORMAT_KEPT` (결합 아님)",
           "부품·유지": "검토 완료 — composition root·인프라 래핑·다음 단계 이관. 이유는 `COMPONENT_KEPT`"}
    for k in KINDS:
        if by_kind[k] or a.all:
            print(f"  {k:<8}{by_kind[k]:>5}   {why[k]}")

    print(f"\n  {'폴더':<22}{'합':>4}  " + " ".join(f"{k:>5}" for k in KINDS))
    print("  " + "─" * 66)
    for d, c in sorted(by_dir.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {d:<22}{sum(c.values()):>4}  " + " ".join(f"{c[k] or '':>5}" for k in KINDS))

    print(f"\n  🔴 걸린 파일 — 많은 순")
    print("  " + "─" * 66)
    for f, hits in sorted(per_file.items(), key=lambda kv: -len(kv[1]))[:20]:
        kinds = Counter(k for k, _l, _w in hits)
        print(f"  {str(f.relative_to(ROOT)):<38}{len(hits):>3}  "
              + " · ".join(f"{k}{n}" for k, n in kinds.most_common()))
        for k, line, what in hits[:a.show]:
            print(f"      :{line:<5} [{k}] {what[:60]}")

    print("\n  ▲ **숫자 기본값의 코퍼스 유래는 못 잡는다** — 값만 보면 구분이 안 된다. 읽어야 안다.")
    print("  ⇒ 이 스캔은 **순서를 정하는 데까지**다. 판정은 층별 판독에서 한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
