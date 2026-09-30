"""`ParsedArtifact` → `NormalizedElement`. **여러 파서 출력이 하나로 합쳐지는 자리.**

`runners/_corpus.py` 가 임시로 하던 일을 계약 있는 자리로 올린 것이다.
저쪽은 특정 코퍼스 5판본과 `observed/` 경로가 박혀 있어서 다른 문서에는 못 쓴다.

🔴 **위치를 여기서 정한다** (P-003). 파서가 쪽을 주면 `page_no`, 안 주면 `ref`.
파서가 준 것을 **바꾸지 않고 옮기기만 한다** — 층 2 는 원시 출력이고 통일은 여기 몫이다.
"""
from __future__ import annotations

import hashlib

from rag.schema.document import ParsedArtifact, ParsedBlock, ParserStatus, RawDocument
from rag.schema.element import (ElementType, Lane, NormalizedElement,
                                Provenance, ProvenanceSource, Region, SourceRole)
from rag.schema.locator import Locator

class UnsupportedBlockType(ValueError):
    """파서가 낸 원어를 공통 유형으로 옮길 수 없다.

    🔴 **왜 예외인가 `[실측 2026-09-16 리뷰 지적]`** — 전에는 모르는 원어를 조용히
    `PARAGRAPH` 로 받았다. 새 파서가 `formula`·`chart`·`code`·`form_field` 를 내고
    매핑 등록을 빠뜨리면 **전부 문단으로 변조돼 색인에 들어간다.** 아무도 모른다.
    이 kit 의 규칙(조용한 실패 금지)과 정면으로 어긋난다.

    ▲ `ElementType.UNKNOWN` 을 만들지 않은 이유 — 그러면 하류 전부가
    *"UNKNOWN 이면 어떡하지"* 를 처리해야 한다. **모르는 것을 흘려보내야 할 사례가
    실제로 나오면** 그때 `UNKNOWN + raw_type` 을 더한다. 지금은 멈추는 쪽이 명확하다.
    """


# 파서 원어 → 공통 유형. **여기 없는 원어는 통과하지 못한다** (위 예외를 읽는다)
TYPE_MAP = {
    "text": ElementType.PARAGRAPH, "paragraph": ElementType.PARAGRAPH,
    "heading": ElementType.HEADING, "section_header": ElementType.HEADING,
    "title": ElementType.HEADING, "table": ElementType.TABLE,
    "figure": ElementType.FIGURE, "caption": ElementType.CAPTION,
    "footnote": ElementType.FOOTNOTE, "page_header": ElementType.HEADER,
    "page_number": ElementType.FOOTER, "list": ElementType.LIST,
    # 🔴 `page_footer` 는 **비어 있었다** `[실측 2026-09-18]` — `page_header` 는 있는데
    # 짝이 없었다. 앞 코퍼스에 이 원어가 안 나와서 몰랐을 뿐이고, 다른 코퍼스(슬라이드)를
    # 넣자마자 층 3 이 멈췄다. **멈춘 것이 맞다** — 조용히 버렸으면 꼬리말이 본문으로
    # 색인됐을 것이다. 등록 자체가 "빼기로 한 것" 이라는 선언이다 (규칙 층이 FOOTER 를 뺀다)
    "page_footer": ElementType.FOOTER,
}
LANE_OF = {ElementType.TABLE: Lane.TABLE, ElementType.FIGURE: Lane.FIGURE}


def md_table_to_html(text: str) -> str:
    """markdown 표 → 최소 HTML.

    🔴 **왜 여기인가** — `NormalizedElement` 가 표를 `table_html` 로만 받는다.
    파서가 하면 *"파서가 그렇게 줬다"* 가 거짓이 되고, 안 하면 표가 통째로 막힌다.
    변환은 정규화 층의 일이므로 여기가 맞다.
    ▲ **이건 계약의 결합이다** — CSV·markdown 표를 가진 코퍼스는 전부 HTML 로 번역당한다.
    """
    rows = []
    for line in text.strip().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue                      # 구분선 — 데이터가 아니다
        rows.append(cells)
    if not rows:
        return f"<table><tr><td>{text}</td></tr></table>"
    head = "".join(f"<th>{c}</th>" for c in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:])
    return f"<table><tr>{head}</tr>{body}</table>"


# 좌표계 이름 — **확인된 frame 만** (P-064 · 3f · 실측 2026-09-28). 이름에 단위·DPI 를 넣지 않는다
# frame 이름·추론은 **어댑터 몫**으로 옮겼다 (포맷 결합 정리 · 2026-09-29). 여기 남은 것은 재수출과 계보 dispatch 뿐 —
# generic 층이 `.pdf`·`.jpg` 를 알면 다음 파서가 올 때 여기를 또 고쳐야 한다
from rag import registry                                             # noqa: E402  파싱본 계보 → 어댑터 훅
from rag.schema.element import IMAGE_NATIVE, PDF_RENDER            # noqa: E402,F401  재수출(옛 import 경로 호환)


def coordinate_space_of(art: ParsedArtifact) -> str | None:
    """이 파싱본의 좌표가 **어느 frame** 인가 — 기록된 메타데이터에서 **복원**한다. 추측하지 않는다.

    1. 파서가 `parser_config["coordinate_space"]` 로 선언했으면 그것
    2. 아니면 계보에서 — `parser_id`(또는 사람 검증판의 `base_parser_id`)가 `databricks/…` 면 그 어댑터가
       `parser_config` 로 복원한다(`dbx_json.coordinate_space_for`). 사람 검증판(`human-verified/opus-read`)도
       좌표는 벤더 것을 그대로 옮겼다(R4 90/90 동일 실측) — 계보가 같다
    3. 그 밖은 `None` — 모른다. 🔴 `None` 은 비교 불가다(`Region.comparable_with`)

    ▲ 같은 producer 라도 입력 형식에 따라 frame 이 다르다 — 그래서 producer 이름 하나로 뭉개지 않는다.
    """
    cfg = art.parser_config or {}
    declared = cfg.get("coordinate_space")
    if declared:
        return str(declared)
    # 선언이 없는 옛 파싱본 — 계보(`parser_id`, 사람 검증판은 `base_parser_id`)로 **그 어댑터**를 찾아 묻는다.
    # 🔴 이 층은 파서 이름도 확장자도 모른다 — 복원 규칙은 어댑터의 `coordinate_space_for` 훅에 있다 (부품직결 정리 · 2026-09-29)
    for pid in (art.parser_id, cfg.get("base_parser_id")):
        cls = registry.parser_for_id(str(pid)) if pid else None
        if cls is not None:
            return cls.coordinate_space_for(cfg)
    return None


def to_region(coord: list[float] | None, surface: Locator, coordinate_space: str | None) -> Region | None:
    """`ParsedBlock.bbox`([x0, top, x1, bottom]) → `Region`. **좌표 숫자는 그대로 옮긴다** — 변환하지 않는다.

    🔴 **왜 생겼나 `[실측 2026-09-16]`** — 전에는 이 변환이 **아예 없어서** 파서가 준 좌표가
    층 3 에서 통째로 사라졌다. 좌표가 없으면 figure crop 도 하이라이트도 못 한다.
    ▲ 층 2 의 `ParsedBlock.bbox` 는 **파서 원본 표현**이라 이름을 안 바꾼다 — 정규화된 기하가 `Region` 이다.
    회전은 **아직 안 쟀다.**
    """
    if not coord or len(coord) != 4:
        return None
    x0, top, x1, bottom = (float(v) for v in coord)
    return Region(locator=surface, coordinate_space=coordinate_space,
                  x0=x0, top=top, x1=x1, bottom=bottom)


def element_id(document_id: str, page_no: int | None, unit: str, ref: str | None,
               serial: int) -> str:
    """element_id 정규화 규칙 (P-064 · `knowledge/locator-contract.md` §4).

    - **정수 순번 있음** → `{doc}::p{n}[::{ref}]::e{serial}` — **기존 형식 그대로.** PDF·슬라이드 ID 를
      한 바이트도 안 바꾸기 위한 호환이다. `p` 는 unit 과 무관한 **옛 표기**이지 "쪽" 이라는 뜻이 아니다
    - **순번 없음 + ref** → `{doc}::{unit}:r{sha256(ref)}::e{serial}`. ref 는 **불투명 값**이라 원문을
      ID 에 넣지 않는다 — DOM 경로·제목·외부 참조에 `::`·`/`·`#`·공백·한글이 무엇이든 올 수 있다.
      🔴 digest 입력은 **ref 의 UTF-8 바이트 그대로**다. 소문자화·strip·URL/유니코드 정규화를 하지
      않는다 — ref 가 바뀌면 identity 도 바뀐다는 단순한 계약이 재현성이 가장 좋다
    - **둘 다 없음** → `{doc}::e{serial}` — 위치 없는 element (P-064 ⑥ · 3d 확정). 위치 조각을
      지어 넣지 않는다. 꼬리 유일성만으로 identity 가 선다

    어느 경우든 꼬리는 `e{serial}` 이다 — `chunkers/strategies/block.py` 가 이것만 떼어 chunk_id 를 만든다.
    """
    if page_no is not None:
        return f"{document_id}::p{page_no}" + (f"::{ref}" if ref else "") + f"::e{serial}"
    if ref:
        digest = hashlib.sha256(ref.encode("utf-8")).hexdigest()
        return f"{document_id}::{unit}:r{digest}::e{serial}"
    return f"{document_id}::e{serial}"


def _region_on(coord: list[float] | None, page_no: int | None, unit: str,
               coordinate_space: str | None, parsed_id: str) -> Region | None:
    """좌표를 surface 위에 놓는다. **쪽을 모르는데 좌표가 있으면 선다** — 어느 surface 의 좌표인지 모르면
    하이라이트가 엉뚱한 쪽을 연다. 쪽을 지어내서(page=1) 붙이지 않는다 (P-064 ①)."""
    if not coord:
        return None
    if page_no is None:
        raise ValueError(f"{parsed_id}: 좌표가 있는데 그릇에 쪽 번호가 없다 — 어느 쪽 좌표인지 모른다")
    return to_region(coord, Locator(unit=unit, index=page_no), coordinate_space)


def build_elements(art: ParsedArtifact, doc: RawDocument, *,
                   unit: str = "page") -> list[NormalizedElement]:
    """한 파서 결과를 공통 형태로 옮긴다.

    `unit` 은 **쪽 그릇(`raw_pages`)의 위치 단위**다 — 코퍼스가 정한다. 쪽 없는 그릇(`raw_units`)은
    파서가 `RawUnit.element_unit` 으로 스스로 밝히므로 이 인자를 안 쓴다.

    🔴 **폐기한 옛 계약** (P-064 ⑤) — *"파서가 `extra["ref"]` 를 주면 `page_no` 는 비운다"*.
    코드는 그렇게 한 적이 없고(ref 가 있어도 쪽을 복사했다), 계약으로도 틀렸다: **index 와 ref 는
    독립이다.** 쪽 8 의 shape 17 은 둘 다 있어야 위치가 성립한다. 지금 규칙은 — `page_no` 는
    **그릇이 실제로 가진 순번**이고, 없으면(HTML·MD 문서 그릇) 지어내지 않고 `None` 이다.
    """
    if art.status is ParserStatus.FAILED:
        # 실패를 빈 목록으로 바꾸지 않는다 — "내용이 없다" 로 둔갑한다
        raise ValueError(f"{art.parsed_id}: status=failed — {art.error}")

    prov_src = ProvenanceSource(parsed_id=art.parsed_id, parser_id=art.parser_id,
                                role=SourceRole.TEXT)
    out: list[NormalizedElement] = []
    seq: dict[int | None, int] = {}       # 쪽 안 순서 — `order_in_page` 가 된다
    serial = 0                            # 🔴 **문서 전역 일련번호** — element_id 꼬리가 된다
    cs = coordinate_space_of(art)         # 좌표 frame — 파싱본 하나에 하나 (3f)
    for u in art.units(unit):
        # 그릇이 **실제로 가진** 정수 순번 — PDF 쪽 그릇이면 쪽 번호, 문서 그릇이면 None.
        # 🔴 그릇의 locator 를 element 에 복사하지 않는다 — 문서 그릇의 `unit="document"` 가
        # element 로 내려오면 블록마다 가진 DOM 경로·block 번호가 뭉갠다. element 는 블록 ref 를 쓴다
        page_no = u.locator.index if u.locator is not None else None
        el_unit = u.element_unit
        blocks: list[ParsedBlock] = u.blocks or []
        if not blocks and u.text:
            # 좌표도 블록도 못 주는 파서 — 페이지 전체가 한 덩어리다. 그것도 사실이다
            blocks = [ParsedBlock(block_type="text", text=u.text)]
        for b in blocks:
            et = TYPE_MAP.get(b.block_type)
            if et is None:
                raise UnsupportedBlockType(
                    f"{art.parsed_id}: 모르는 block_type={b.block_type!r} — "
                    f"`rag/normalize/build.py` 의 TYPE_MAP 에 등록한다 "
                    f"(아는 것: {', '.join(sorted(TYPE_MAP))})")
            body = (b.text or "").strip()
            if not body and not b.html and not (b.extra.get("description") or "").strip():
                continue                  # 빈 블록은 색인에 넣지 않는다 (G-03)
                                          # ▲ description 은 **비었다고 보지 않는다** — 그림은
                                          # 원문이 없고 생성 설명만 있는 것이 정상이다

            # 🔴 파서만 아는 신호 — **필드가 이미 있는데 안 채우고 있었다** `[실측 2026-09-16]`.
            # confidence 282/282 · description 48/48 이 층 3 에서 통째로 사라졌다.
            # description 이 없어지면 figure 는 **빈 블록으로 판정돼 버려진다**(실측 6건)
            conf = b.extra.get("confidence")
            desc = (b.extra.get("description") or "").strip() or None
            ref = b.extra.get("ref")
            meta: dict = {}
            if u.locator is None and ref:
                # 🔴 **그릇 위치를 모르면 블록 ref 도 원문 위치가 아니다** (P-064 · 3d). Databricks 의
                # `el:{id}` 는 **벤더 출력 안의** 식별자다 — 원문 어디인지 말하지 않는다. 위치 칸에 두면
                # 위치가 있는 척을 하고, 쪽 element 와 unit 이 달라 한 청크에 섞일 때 청킹이 선다.
                # 버리지 않는다 — 출처 추적용으로 metadata 에 둔다
                meta["vendor_ref"], ref = ref, None
            # 🔴 **index 와 ref 는 배타가 아니다** `[실측 2026-09-16]` — 슬라이드 8 의 shape 17,
            # 시트 3 의 B4:H19 는 **둘 다 있어야 위치가 성립한다.** 전에는 ref 가 있으면
            # 정수 위치를 버려서 "몇 번째 슬라이드인지" 가 조용히 사라졌다
            key = page_no
            seq[key] = seq.get(key, -1) + 1
            serial += 1
            table_html = b.html or (md_table_to_html(body) if et is ElementType.TABLE else None)
            out.append(NormalizedElement(
                # 🔴 **꼬리(`e<n>`)는 문서 안에서 유일해야 한다** `[실측 2026-09-16]`.
                # `chunkers/strategies/block.py` 가 `element_id.split("::")[-1]` 로 chunk_id 를
                # 만든다. 쪽별 순번을 쓰면 `e0` 이 쪽마다 나와서 **282개 청크가 27개로 뭉갠다** —
                # 색인에서 조용히 덮어써진다. 쪽 안 순서는 `order_in_page` 가 따로 갖는다
                element_id=element_id(doc.document_id, page_no, el_unit, ref, serial),
                document_id=doc.document_id,
                unit=el_unit,
                page_no=page_no,
                ref=ref,
                metadata=meta,
                order_in_page=seq[key],
                element_type=et,
                text=None if et is ElementType.TABLE else body,
                table_html=table_html,
                region=_region_on(b.bbox, page_no, el_unit, cs, art.parsed_id),
                confidence=float(conf) if conf is not None else None,
                description=desc,
                # 🔴 **출처를 파서 이름으로 남긴다.** ai_parse 내부가 VLM 이어도 우리는 어느
                # 모델인지 모른다 — "vlm/?" 라고 쓰면 아는 척이 된다. 아는 것만 적는다
                description_source=art.parser_id if desc else None,
                provenance=Provenance(sources=[prov_src], lane=LANE_OF.get(et, Lane.PROSE),
                                      selection_rule=f"single_parser={art.parser_id}"),
                doc_type=doc.doc_type, facets=doc.facets,
                valid_from=doc.valid_from, valid_until=doc.valid_until,
            ))
    return out


class FusionNotWired(NotImplementedError):
    """artifact 둘 이상을 한 문서로 합치는 규칙이 **아직 없다** (P0-4b).

    🔴 왜 예외인가 — `build_elements` 는 artifact 하나를 전제로 element_id 꼬리(serial)를 0 부터 세고
    provenance 를 그 파서 하나로 박는다. 둘을 각각 돌려 이어붙이면 꼬리가 겹쳐 청크가 조용히 뭉갠다
    (282→27 사고와 같은 기제). 합칠 규칙(어느 파서가 어느 element 유형에서 이기나)은 근거를 잰 뒤에
    정한다 — 그 전까지 두 벌은 **따로 색인해 비교**한다 (RUNBOOK §2).
    """


def build_document(arts: list[ParsedArtifact], doc: RawDocument, *,
                   unit: str = "page") -> list[NormalizedElement]:
    """문서 하나의 element 입구 — **artifact 목록**을 받는다 (P0-4a L3).

    지금은 채택 1개만 통과시키고 `build_elements` 에 그대로 위임한다(본문 무변경 — R4 바이트 동일).
    둘 이상이면 `FusionNotWired` 로 선다. 4b 가 selection·fusion 을 구현하는 자리가 여기다 —
    호출처(`_corpus.load_elements`)는 그때 안 바뀐다.
    """
    if not arts:
        raise ValueError(f"{doc.document_id}: artifact 가 하나도 없다 — 빈 목록을 빈 element 로 바꾸지 않는다")
    if len(arts) > 1:
        raise FusionNotWired(
            f"{doc.document_id}: artifact {len(arts)}개({', '.join(a.parser_id for a in arts)}) — "
            f"합치는 규칙(selection·fusion)이 아직 없다 (P0-4b). 두 벌은 따로 색인해 비교한다 (RUNBOOK §2)")
    return build_elements(arts[0], doc, unit=unit)


def locator_coverage(elements: list[NormalizedElement]) -> dict[str, int]:
    """위치를 **얼마나 모르는가** — P-064 가 위치 없음을 허용한 대가로 반드시 재는 수.

    - `exact`   — 정수 순번이 있다 (쪽·슬라이드). ref 도 있으면 여기 센다
    - `partial` — ref 만 있다 (DOM 경로·block 번호). 위치는 알지만 정수 순서는 없다
    - `none`    — 로컬 위치가 없다. 검색은 되고 인용이 "위치 미상" 으로 떨어진다

    ▲ 임계(PDF 는 `none > 0` 이면 경고 등)는 **코퍼스별 정책**이라 여기 없다 — 수만 낸다.
    이건 적격성(`NO_SEARCH_PATH`)이 아니다: 위치 없는 element 도 검색 대상이다.
    """
    out = {"exact": 0, "partial": 0, "none": 0}
    for e in elements:
        loc = e.locator
        out["none" if loc is None else "exact" if loc.index is not None else "partial"] += 1
    return out


__all__ = ["build_elements", "element_id", "locator_coverage", "md_table_to_html", "to_region", "coordinate_space_of", "UnsupportedBlockType"]
