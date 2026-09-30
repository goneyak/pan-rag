"""정규화된 element 를 **골든셋 Factory 가 읽는 jsonl** 로 내보낸다.

```
./run.sh export-elements            # corpus/elements/<판본>.jsonl
```

**왜 필요한가** — `golden_material.py`(Factory 1단)는 *"한 줄이 element 하나"* 인 jsonl 을
받는데(필수 `doc_id`·`text` · 선택 `page`·`type`), 이 프로젝트의 파싱본은
`corpus/parsed/<문서>.parsed.json` 이다.

🔴 **Factory 쪽을 고치지 않는다.** 그건 study-rag 가 정본인 사본이고, 여기서 고치면 갈라진다
(파일 머리말 규약). **이 프로젝트가 자기 형식을 맞춰서 내보내는 것**이 옳은 방향이다.

▲ `corpus/` 는 훅이 `ls`·`cat` 으로 못 읽게 막는다. 여기서는 `_corpus.load_elements()` 를
타므로 정상 경로다 — **읽기만 하고 쓰지 않는다.**
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import documents, load_artifact, merged_sources_map    # noqa: E402
from _corpus import load_elements                                   # noqa: E402

# 🔴 목록을 박지 않는다 — 정본은 `_corpus.documents()` 하나다
OUT = ROOT / "corpus" / "elements"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 🔴 **뺀 것을 말한다** `[실측 2026-09-18]` — 합친 문서와 그 부분 슬라이드가 둘 다
    # `corpus/parsed/` 에 있어서 합계가 **180**(실제 90)으로 나왔다. 이제 `documents()` 가
    # 부품을 빼는데, **조용히 빼면** 다음 사람이 "부품이 왜 안 나오지" 를 다시 조사한다
    for whole, parts in merged_sources_map().items():
        print(f"  ▲ 부품 {len(parts)}개는 뺐다 — '{whole}' 에 이미 들어 있다 "
              f"(일부러 보려면 `documents(include_derived=True)`)")
    total = 0
    for ed in documents():
        els = load_elements(ed)
        # 🔴 **doc_id 는 파일명이 아니라 파싱본이 선언한 문서다** `[2026-09-21]`.
        # RUNBOOK §2: *"gold 는 source_document_id 에 붙는다 — 파서를 바꿔도 살아남는다.
        # 그래서 같은 골든셋으로 파서를 비교할 수 있다."* 파일명을 쓰면 **골든셋이
        # 파서에 묶여** 레인을 하나 추가할 때마다 문항을 다시 써야 한다.
        # ⇒ 파일 = 레인, `document_id` = 문서. 레인은 `--parsed <파일>` 로 **명시해서** 고른다
        doc_id = load_artifact(ed, warn_drift=False).document_id
        lines = []
        for e in els:
            # 🔴 **표는 `text` 가 비어 있고 `table_html` 에 있다.**
            # 처음엔 `e.text` 만 꺼냈다가 표를 통째로 버렸다 — 재료 발췌가
            # "table 0자 · 반복 라벨 0개 · 구조 함정 0곳" 을 냈다(실측 2026-09-15).
            # Factory 의 `cross_doc_labels`·헤더 소실 검사는 **HTML `<tr><td>` 를 파싱**하므로
            # `table_html` 을 그대로 주는 것이 맞다. 평문으로 펴서 주면 그 검사들이 죽는다
            body = (e.table_html or "") if e.element_type.value == "table" else (e.text or "")
            lines.append(json.dumps({
                "doc_id": doc_id,
                # `page` 는 골든셋 기준으로 맞춘다 — `page_no` 가 1-based 라 그대로 쓴다.
                # 어긋나면 재료가 가리키는 쪽을 사람이 열었을 때 딴 쪽이 열린다
                "page": e.page_no,
                "type": e.element_type.value,
                "text": body,
                # 위치의 나머지 두 칸 (P-064 · 3e). `page` 만으로는 쪽 없는 문서의 조각이
                # **어디인지 말할 수 없다.** 뒤에 붙인다 — 앞 키 순서를 읽는 쪽이 있어도 안 깨진다
                "unit": e.unit,
                "ref": e.ref,
            }, ensure_ascii=False))
        (OUT / f"{ed}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        total += len(els)
        print(f"  {ed}  element {len(els):>5}")
    print(f"■ 합계 {total:,} element → {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
