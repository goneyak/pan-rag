"""코퍼스 **정본** — 어떤 문서가 있고, 그 문서의 element·구조를 어떻게 얻나.

🔴 **이 파일의 앞 판은 스스로 폐기를 예고해 뒀다** — *"정식 변환이 아니다. 파서 어댑터가
아직 없어서 파싱본을 최소 변환하는 것이고, 어댑터가 생기면 이 파일은 버린다."*
**어댑터는 생겼다**(`rag/parsers/dbx_json.py`). 그래서 변환을 버리고 **정식 경로**를 쓴다:

    ParsedArtifact  →  build_elements()  →  NormalizedElement[]
                    →  parsed_outline    →  DocumentStructure

## 무엇이 바뀌었나 `[2026-09-17 · 전수 점검 7단계 첫 칼]`

| 앞 판 | 지금 |
|---|---|
| `DOCS = ["2025-08", …]` **목록을 박았다** | `corpus/parsed/` 에서 **찾는다** |
| `PARSED = ROOT/"observed"/…` · `SRC = ROOT/"source"` | 🔴 **둘 다 이 프로젝트에 없는 폴더다** — 뺐다 |
| 손으로 쓴 `TYPE_MAP` 최소 변환 | `rag/normalize/build_elements()` — 층 3 정본 |
| PDF 원본을 다시 열어 북마크로 구조 | `parsed_outline` — **포맷 무관** (P-012) |

🔴 **목록을 박지 않는 것이 요점이다.** 코퍼스 목록 정본이 이 저장소에 **네 벌** 있었고
(`_corpus.DOCS` · `eval_run.EDITIONS` · `misread_audit.DOCS` · `export_elements.EDITIONS`)
서로 갈라지면 *"어느 판으로 잰 결과인가"* 를 알 수 없다. 여기가 정본이고 나머지는 온다.

▲ **파싱본이 정본이고 파서를 다시 돌리지 않는다** — 파싱은 재현되지 않는다 (P-008).
`corpus/vendor/` 원본은 보관하되 여기서 열지 않는다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry
from rag.normalize.build import build_document, build_elements
from rag.schema.document import EditionSource, ParsedArtifact, ParserStatus, RawDocument
from rag.schema.element import NormalizedElement
from rag.structure.base import DocumentStructure
from rag.structure.parsed_outline import ParsedOutlineSource

#: 파싱본이 사는 곳. **코퍼스 설정은 `corpus/` 에 둔다** (CLAUDE.md)
PARSED_DIR = ROOT / "corpus" / "parsed"

#: 파싱본 파일 이름 규약 — `./run.sh parse` 가 내는 형식
SUFFIX = ".parsed.json"


class CorpusEmpty(RuntimeError):
    """파싱본이 하나도 없다. 🔴 **빈 목록을 조용히 돌려주지 않는다** —
    그러면 모든 측정이 *"0건인데 통과"* 로 나오고 아무도 못 알아챈다."""


def parsed_paths(parsed_dir: Path | None = None) -> list[Path]:
    """파싱본 경로 목록. **이름순으로 결정적이다** — 런끼리 비교하려면 순서가 고정이어야 한다."""
    directory = PARSED_DIR if parsed_dir is None else Path(parsed_dir)
    return sorted(directory.glob(f"*{SUFFIX}")) if directory.is_dir() else []


#: 합친 문서가 자기 부품을 적어두는 `parser_config` 키. `pages_to_doc` 가 넣는다.
#: 🔴 **이름 규약이 아니라 이 키가 정본이다** — `_s06` 같은 접미로 추측하면
#: `parse.py`·`corpus_profile.py` 가 *"이름에서 추측하지 않는다"* 로 막아둔 것을 다시 하는 것이다
MERGED_SOURCES_KEY = "merged_sources"


def merged_sources_map(parsed_dir: Path | None = None) -> dict[str, list[str]]:
    """**본선 문서 → 그것을 이루는 부분 문서 id 들.** 합친 문서가 없으면 빈 dict.

    🔴 **왜 있나** `[실측 2026-09-18]` — `corpus/parsed/` 에 합친 문서 1개와 그 부분
    슬라이드 5개가 **같이** 있었고, `documents()` 가 6개를 돌려줘서 소비자 4곳이 전부
    **두 번 셌다**: `export_elements`(재료 두 벌) · `eval_run.EDITIONS`(평가 모집단 두 배) ·
    `misread_audit`·`section_match_audit`(**§2 게이트 분모 두 배**).
    에러는 안 났다 — 그럴듯한 숫자가 나왔을 뿐이다 (RUNBOOK §0-b "조용한 무효").

    ▲ **전체 검증을 안 탄다** — `parser_config` 한 칸만 보려고 `ParsedArtifact` 를
    통째로 세우면 낡음 경고가 매 호출마다 쏟아진다. 여기선 raw json 을 읽는다.
    """
    out: dict[str, list[str]] = {}
    for path in parsed_paths(parsed_dir):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8")).get("parser_config") or {}
        except (OSError, ValueError):
            continue                     # 깨진 파싱본은 load_artifact 가 제대로 터뜨린다
        raw = cfg.get(MERGED_SOURCES_KEY)
        if not raw:
            continue
        # `pages_to_doc` 는 쉼표로 이은 **파일명** 문자열을 넣는다. 목록으로 바뀌어도 받는다
        names = raw if isinstance(raw, list) else str(raw).split(",")
        parts = []
        for n in names:
            n = str(n).strip()
            if n.endswith(SUFFIX):
                n = n[: -len(SUFFIX)]
            if n:
                parts.append(n)
        if parts:
            out[path.name[: -len(SUFFIX)]] = parts
    return out


def derived_documents(parsed_dir: Path | None = None) -> set[str]:
    """**다른 문서의 부품으로 등재된** 문서 id 들. 본선이 아니다."""
    mine = {p.name[: -len(SUFFIX)] for p in parsed_paths(parsed_dir)}
    return {d for parts in merged_sources_map(parsed_dir).values() for d in parts} & mine


def documents(*, include_derived: bool = False, parsed_dir: Path | None = None) -> list[str]:
    """이 코퍼스의 **본선** 문서 id 목록. **박지 않고 찾는다.**

    🔴 **부품은 기본으로 빠진다** — 합친 문서와 그 부분 슬라이드가 같이 있으면
    모든 측정의 분모가 두 배가 된다 (`merged_sources_map()` docstring).
    부품을 일부러 보려면 `include_derived=True`. **합친 문서가 없으면 아무것도 안 빠진다.**
    """
    directory = PARSED_DIR if parsed_dir is None else Path(parsed_dir)
    paths = parsed_paths(directory)
    if not paths:
        raise CorpusEmpty(
            f"{directory} 에 파싱본이 없다 — `./run.sh parse` 를 먼저 돌린다. "
            f"(코퍼스 폴더가 아예 없으면 `corpus.example/` 를 복사해 만든다)")
    ids = [p.name[: -len(SUFFIX)] for p in paths]
    if include_derived:
        return ids
    drop = derived_documents(directory)
    kept = [d for d in ids if d not in drop]
    # 🔴 **전부 부품일 수는 없다** — 그러면 본선이 0개인데 조용히 빈 목록이 나간다
    if not kept:
        raise CorpusEmpty(
            f"{directory} 의 파싱본 {len(ids)}개가 **전부 다른 문서의 부품**으로 등재돼 있다 — "
            f"본선 문서가 없다. `parser_config.{MERGED_SOURCES_KEY}` 를 확인한다")
    return kept


def default_document() -> str:
    """인자를 안 주면 쓸 문서. **첫 문서**다 — 특정 판본 이름을 박지 않는다."""
    return documents()[0]


def path_of(doc_id: str, *, parsed_dir: Path | None = None) -> Path:
    directory = PARSED_DIR if parsed_dir is None else Path(parsed_dir)
    if not doc_id or doc_id in (".", "..") or "/" in doc_id or "\\" in doc_id:
        raise ValueError("document artifact name must be a single filename stem")
    p = directory / f"{doc_id}{SUFFIX}"
    if not p.is_file():
        raise FileNotFoundError(
            # 🔴 **부품까지 같이 보여준다** — 부품을 일부러 열려는 사람에게
            # "없다" 고 말하면 오타인지 미생성인지 못 가른다
            f"파싱본이 없다: {p}\n  있는 것: {', '.join(documents(include_derived=True, parsed_dir=directory))}")
    return p


def parser_drift(art: ParsedArtifact) -> str | None:
    """파싱본이 **지금 파서보다 낡았나.** 낡았으면 사유, 아니면 `None`.

    🔴 **왜 필요한가** `[실측 2026-09-17]` — `kettle-m*` 파싱본이 `'## 3. 주의사항'` 을
    들고 있었다. P-012 가 파서에서 고친 버그인데 파싱본은 그 **이전** 것이었고,
    구조 매칭이 **22%** 로 나왔다(같은 문서가 `toy` 에서는 100%). **낡은 줄 알 방법이 없었다.**

    ▲ **이게 잡는 것은 절반이다** — `parser_version` 을 **올렸을 때만** 걸린다.
    로직을 고치고 판을 안 올리면 여기도 못 잡는다(P-024 의 본체는 그 규율이다).
    그래도 절반은 자동이 되고, **못 잡는 절반이 무엇인지가 명시된다.**
    """
    impl = registry.available("parser")["parser"]
    if art.parser_id not in impl:
        # 🔴 **"없다" 고 말하지 않는다** `[실측 2026-09-17]` — 등록이 안 된 이유가
        # *미구현* 일 수도 *설치 안 됨* 일 수도 있고, 둘은 다음 수가 다르다.
        # 처음 판은 "없다" 라고 단정해서 **거짓 진단**을 냈다
        # (`databricks` 파서는 있는데 SDK 가 없어 안 올라온 것이었다).
        why = [v for k, v in registry.unavailable.items() if k.endswith(art.parser_id.split("/")[0])]
        return (f"파싱본의 파서 '{art.parser_id}' 가 **지금 등록돼 있지 않다** — "
                + (f"적재 실패: {why[0]}" if why
                   else f"등록된 것: {', '.join(impl) or '(없음)'}")
                + ". 미구현인지 설치 안 됨인지는 `./run.sh parts` 가 가른다")
    now = getattr(registry.get("parser", art.parser_id), "parser_version", None)
    if now is not None and str(now) != str(art.parser_version):
        return (f"파서 판이 다르다 — 파싱본 v{art.parser_version} ≠ 지금 v{now}. "
                f"결정적 파서면 `./run.sh parse` 로 다시 뽑는다 "
                f"(비결정적 파서는 재생성하지 않는다 — P-008)")
    return None


def load_artifact(doc_id: str, *, warn_drift: bool = True) -> ParsedArtifact:
    """파싱본 하나. 🔴 **실패로 기록된 파싱본을 성공처럼 읽지 않는다.**

    ▲ 낡음은 **막지 않고 알린다** — 비결정적 파서의 파싱본은 재생성하면 안 되고(P-008),
    막아버리면 그 코퍼스가 통째로 잠긴다. **조용한 것만 없앤다.**
    """
    src = path_of(doc_id)
    art = ParsedArtifact.model_validate_json(src.read_text(encoding="utf-8"))
    if art.status is ParserStatus.FAILED:
        raise ValueError(f"{doc_id}: 파싱 실패로 기록된 파일이다 — {art.error}")
    if warn_drift:
        why = parser_drift(art)
        if why:
            print(f"  ▲ **파싱본이 낡았을 수 있다** [{doc_id}] — {why}")
    return art


def load_elements(doc_id: str, *, unit: str = "page") -> list[NormalizedElement]:
    """층 3 element. **`loss.py` 와 같은 경로를 탄다** — 정본이 둘이면 측정이 갈라진다."""
    src = path_of(doc_id)
    art = load_artifact(doc_id)
    doc = RawDocument(
        document_id=art.document_id, source_path=str(src), source_filename_raw=src.name,
        content_hash="sha256:" + hashlib.sha256(src.read_bytes()).hexdigest(),
        mime_type="application/json", doc_type="unknown")
    # P0-4a L3 — 입구는 artifact **목록**이다. 지금은 채택 1개; 둘이면 `FusionNotWired` 로 선다
    return build_document([art], doc, unit=unit)


def load_structure(doc_id: str, *, unit: str = "page") -> DocumentStructure:
    """문서 뼈대. **포맷 무관 어댑터를 쓴다** (P-012) — PDF 원본을 다시 열지 않는다.

    ▲ 앞 판은 `find_pdf()` 로 원본 PDF 를 찾아 북마크를 읽었다. 그래서
    **PDF 가 아닌 코퍼스에서는 구조가 통째로 없었다.**
    """
    art = load_artifact(doc_id)
    return ParsedOutlineSource(unit=unit).build(path_of(doc_id), doc_id, artifact=art)



def lexical_document_metadata(parsed_dir: Path | None = None) -> dict:
    """Optional explicit metadata keyed by artifact filename stem, never inferred."""
    directory = PARSED_DIR if parsed_dir is None else Path(parsed_dir)
    path = directory / "document_metadata.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("document_metadata.json must be an object")
    known = {p.name[:-len(SUFFIX)] for p in parsed_paths(directory)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"metadata references unknown parsed artifact: {key}")
        if not isinstance(value, dict) or set(value) - {"facets", "doc_type", "legacy_unit"}:
            raise ValueError(f"invalid document metadata fields: {key}")
        facets = value.get("facets", {})
        if not isinstance(facets, dict) or any(
                not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                for k, v in facets.items()):
            raise ValueError(f"invalid document facets: {key}")
        for name in ("doc_type", "legacy_unit"):
            if name in value and (not isinstance(value[name], str) or not value[name].strip()):
                raise ValueError(f"invalid {name}: {key}")
    return data


def load_lexical_document(doc_id: str, *, parsed_dir: Path | None = None,
                          metadata: dict | None = None):
    """Read one artifact once and reconstruct with its declared document semantics."""
    src = path_of(doc_id, parsed_dir=parsed_dir)
    raw = src.read_bytes()
    art = ParsedArtifact.model_validate_json(raw)
    if art.status is ParserStatus.FAILED:
        raise ValueError(f"{doc_id}: 파싱 실패로 기록된 파일이다 — {art.error}")
    fields = (metadata or {}).get(doc_id, {})
    facets = fields.get("facets", {})
    units = {u.element_unit for u in art.raw_units}
    unit = fields.get("legacy_unit", "page")
    # RawUnit is authoritative; the override applies only to legacy raw_pages.
    if not art.raw_pages and len(units) == 1:
        unit = next(iter(units))
    doc = RawDocument(document_id=art.document_id, source_path=str(src),
                      source_filename_raw=src.name,
                      content_hash="sha256:" + hashlib.sha256(raw).hexdigest(),
                      mime_type="application/json", doc_type=fields.get("doc_type", "unknown"),
                      facets=facets, edition_source=EditionSource.MANUAL if facets.get("edition")
                      else EditionSource.UNKNOWN)
    elements = build_document([art], doc, unit=unit)
    outline = ParsedOutlineSource(unit=unit).build(src, art.document_id, artifact=art)
    return art, elements, outline


# ── 색인 — 이름 규약은 `index/<run>-<문서>` ────────────────────────────
#: 🔴 **여기도 정본을 하나로 둔다.** 앞 판은 `query.py` 가 `"R2-2026-08"` 을 박고
#: `eval_run.py` 가 `f"{INDEX_RUN}-{ed}"` 를 따로 만들고 있었다 — 규약이 두 곳이면
#: 한쪽만 고쳐도 **조용히 서로 다른 색인을 본다**
INDEX_DIR = ROOT / "index"


class IndexMissing(RuntimeError):
    """색인이 없다. 🔴 **빈 배열로 진행하지 않는다** — 전에는 `numpy` 가
    *"need at least one array to concatenate"* 로 죽었고, 그 메시지는
    **무엇이 없는지 아무것도 말해주지 않는다.**"""


def index_paths(run: str | None = None) -> list[Path]:
    """`index/<run>-<문서>` 목록. `run` 을 주면 그 런만."""
    if not INDEX_DIR.is_dir():
        return []
    pref = f"{run}-" if run else ""
    return sorted(p for p in INDEX_DIR.glob(f"{pref}*")
                  if p.is_dir() and (p / "embeddings.npy").is_file())


def index_dir(run: str, doc_id: str) -> Path:
    return INDEX_DIR / f"{run}-{doc_id}"


def default_index() -> Path:
    """인자를 안 주면 쓸 색인. **첫 것**이다 — 런·판본 이름을 박지 않는다."""
    paths = index_paths()
    if not paths:
        raise IndexMissing(
            f"{INDEX_DIR} 에 색인이 없다 — `./run.sh ... embed_run.py <문서>` 를 먼저 돌린다")
    return paths[0]


# ── 공급자 원본 · 원본 문서 ────────────────────────────────────────────
#: `corpus/README.md` 가 정한 자리 — docs=원본 문서 · vendor=공급자가 준 원본
DOCS_DIR = ROOT / "corpus" / "docs"
VENDOR_DIR = ROOT / "corpus" / "vendor"


def source_doc(doc_id: str) -> Path | None:
    """원본 문서 경로. 🔴 **이름에서 축을 추측하지 않는다** — 앞 판은
    `"2025년 8월"` 같은 **한국어 월 이름**으로 매칭해서 다른 코퍼스에서는 못 찾았다."""
    for p in sorted(DOCS_DIR.glob(f"{doc_id}.*")) if DOCS_DIR.is_dir() else []:
        return p
    return None


def vendor_raw(doc_id: str) -> Path | None:
    """공급자가 준 원본(ai_parse JSON 등). **계약 형식이 아니다** — 대조용이다.

    🔴 앞 판은 이 자리에 **저장소 밖 절대경로**를 박아뒀다
    **저장소 밖의 다른 폴더**를 가리켰다. 배포본에 남의 폴더 구조가 실리고,
    다른 기계에서는 **그냥 안 돈다.**
    """
    if not VENDOR_DIR.is_dir():
        return None
    for pat in (f"{doc_id}.ai_parse.json", f"{doc_id}.json"):
        p = VENDOR_DIR / pat
        if p.is_file():
            return p
    return None
