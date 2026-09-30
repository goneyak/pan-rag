# P0-3 — `RawUnit` · `Locator` · `Region` 계약 설계

> 2026-09-28 · **3a 계약 — 합의됨(P-064).** 코드는 3b 부터. 이 문서가 P0-3 계약의 정본이다.
> 근거 inventory 는 `log/2026-09-28-pan-rag-v14.md` §2. 규칙은 `RUNBOOK.md` · 결정은 `DECISIONS.md`.

**한 문장** — **위치는 `Locator(unit, index?, ref?)` 하나로 말하고, 모르는 위치를 지어내지 않는다.**
`RawPage` 는 PDF 파서의 호환 입력으로만 남고, normalize 이후 공통 계약은 `RawUnit` 이다.

**지금 (실측 2026-09-28, 코드 읽기 — 실행 안 함)**

1. `parsers/html.py:102` · `markdown.py:65` — `RawPage(page_no=1)`. page_no 가 필수라 1 을 넣는다
2. `normalize/build.py:140` — `page_no=page.page_no` 무조건 복사 (docstring:88-89 과 어긋남)
3. → element_id `::p1::` · `Span.page_start=1`
4. `context/builder.py:110` — `"p.1"`. **HTML 인용에 거짓 쪽번호**

`databricks.py`→`dbx_json.py:62` 도 bbox 가 없으면 조용히 1쪽이 된다 — 같은 종류의 합성이다.

---

## 1. 🔴 먼저 — 필요한 것의 대부분은 이미 있다

P0-1 과 같은 원칙: **새로 만들지 않고, 있는 것을 정본으로 끌어올린다.**

| 제안 | 이 저장소의 현물 | 판정 |
|---|---|---|
| `Locator(unit, index?, ref?)` | **`NormalizedElement` 의 `unit`(자유 str) · `page_no: int\|None` · `ref`** (`schema/element.py:146-154`) | ✅ **삼중 구조는 층 3 에 이미 있다.** 이름만 `page_no`. 타입으로 뽑아낸다 |
| 범위 위치 | **`Span(unit, page_start?, page_end?, external_ref?)`** (`schema/chunk.py:24`) | ✅ **있다.** 청크는 여러 단위에 걸치므로 점이 아니라 **범위**가 필요하다 — 제안에서 빠졌던 것 |
| 구조 `Locator` | `structure/base.py:60` — **닫힌 enum(page/slide/sheet) + `index` 필수** | 🔴 **이름이 겹치는 두 번째 정본.** 통합 `Locator` 로 흡수한다 |
| unit 없는 위치 | `SourceLocator`(`case.py:83`) · `ContextChunk.page_start`(`generators/base.py:30`) | 🔴 **unit 을 모른다.** 여기가 구멍 |
| `{"doc","page"}` dict | 평가·러너 조인 키 (`parsing_qa.py:75` 외) | 🔴 **타입 밖의 여섯 번째 표현** |
| `RawUnit` | — | 🔴 **없다. 이것만 신설** |
| `Region` | `BBox(page_no 필수, x0,x1,top,bottom)` | ▲ 있다. **page 결합만 푼다** |

⇒ 실제 신설은 **`RawUnit` 하나 + `Locator`/`LocatorRange` 를 이름 있는 타입으로 뽑는 것**이다.

---

## 2. 계약

### 2.1 `Locator` — 논리적 위치 (점)

| 필드 | 타입 | 의미 |
|---|---|---|
| `unit` | `str` (자유) | 위치 단위. `page` · `slide` · `sheet` · `section` · `dom` · `turn` … **enum 으로 닫지 않는다** — 새 포맷마다 코어를 고치게 된다(`element.py:147` 의 기존 판단 유지). 알려진 값 검사는 corpus policy 몫 |
| `index` | `int \| None` (ge=1) | unit 안의 **정수 순번**. 정수 순서가 없는 포맷(DOM·section)은 `None` |
| `ref` | `str \| None` | 코퍼스별 자유 형식 참조. `"f1"` · `"#main/article/p[4]"` · `"turn:184"` |

- **`Locator` 가 있으면 최소 하나** — `index` 와 `ref` 가 둘 다 빈 `Locator` 는 만들지 않는다
- **element 의 위치는 `Locator | None` 이다** (P-064). 모르면 `None` — `unit="unknown"` 도 가짜 위치다
- **`index` 와 `ref` 는 독립이다.** 둘 다 있으면 둘 다 보존한다 — `page 13 + ref f1` 에서 쪽을 버리면 provenance 가 약해진다

### 2.2 `LocatorRange` — 범위 (청크 · 골든 근거 · 인용)

`Span` 의 위치 부분을 그대로 옮긴다: `unit` · `start: int|None` · `end: int|None` · `ref: str|None`.
- **범위는 한 unit 안에서만** — `page 3 → page 5` ✅ · `page 3 → dom #foo` ❌. unit 이 다른 범위는 비교·병합하지 않는다 (`chunk.py:29` 기존 규칙)
- **단일 위치를 범위로 감싸지 않는다** — element 는 `Locator`, 여러 단위에 걸치는 것(청크·골든 근거·인용)만 `LocatorRange`
- 직렬화는 `start: Locator, end: Locator` 가 아니라 **평평한 형태를 유지**한다 — 현 `Span` JSON 과 같아서 청크 artifact 가 안 바뀐다. 의미는 같다(unit 하나를 공유하는 두 끝점)
- 위치 없는 element 만으로 된 청크는 `Span` 위치가 `None` 이다 — 현 `Span._ordered_and_consistent` 의 "최소 하나" 도 같이 푼다
`Span` = `LocatorRange` + `bboxes`(→ `regions`). `SourceLocator` = `LocatorRange` 에 `unit` 이 추가된 것.

### 2.3 `RawUnit` — 층 2 정본 = **파서가 처리한 원문 그릇**

| 필드 | 타입 | 의미 |
|---|---|---|
| `locator` | `Locator \| None` | 이 그릇이 원문 어디인가. **`None` = 모른다** (Databricks 가 쪽을 안 준 element) |
| `element_unit` | `str` | 그릇 안 블록들의 `extra["ref"]` 가 **무슨 단위의 위치인가** — 파서가 실제로 관측한 단위 |
| `text` · `blocks` | 기존과 동일 | 기존 `RawPage` 와 같다 |

- **그릇의 크기는 포맷마다 다르다** — PDF 는 쪽 하나, HTML·MD 는 **문서 하나** (`Locator(unit="document", ref=document_id)`). 🔴 하류는 `RawUnit == page` 라고 가정하지 않는다
- "문서 전체" 는 **아는** 위치다 — `None`(모름)과 섞지 않는다
- 블록 위치 단위: HTML `dom`(DOM 경로) · MD `block`(`block:{i}`) · Databricks 쪽 모름 `element`(`el:{id}`, 벤더 출력 안 식별자). MD 를 `section` 이라 부르지 않는다 — 섹션은 구조 층이 만든다
- PDF 파서는 `RawPage` 를 그대로 내고 `ParsedArtifact.units(unit)` 이 `RawUnit.from_page()` 로 바꾼다. **순서 = 쪽 그릇 먼저, `raw_units` 뒤** — element 일련번호가 이 순서로 매겨진다
- **normalize 이후는 `units()` 만 읽는다.** `raw_pages`·`raw_units` 를 직접 읽는 하류를 만들지 않는다
- `OutlineEntry` = `page_no?` + `ref?` (최소 하나) — **과도기 호환 표현**이다. 위치 의미의 정본은 `Locator` 이고 결국 `locator: Locator` 로 수렴한다

### 2.4 `Region` — 물리 좌표 (3f 로 확정)

| 필드 | 타입 | 의미 |
|---|---|---|
| `locator` | `Locator` | 좌표를 해석할 **surface** — `page_no` 는 좌표의 속성이 아니라 surface 선택자였다(실측) |
| `coordinate_space` | `str \| None` | **확인된** 좌표 frame 만. 모르면 `None` |
| `x0, x1, top, bottom` | `float` | 옛 `BBox` 필드 그대로 — 숫자는 변환하지 않는다 |

**좌표 frame (실측 2026-09-28)** — producer 는 Databricks ai_parse 하나지만 **입력에 따라 frame 이 다르다**:

| `coordinate_space` | 입력 | 확인된 것 | 확인 못 한 것 |
|---|---|---|---|
| `databricks.ai_parse.image_native` | 이미지(JPG·PNG) | 원본 픽셀 1:1 (R4 960×540 · x 18~947 · y 9~536) · 원점 좌상단 · y 아래로 | — |
| `databricks.ai_parse.pdf_render` | PDF | 원점 좌상단 · y 아래로 · **pt 아님**(econ x 최대 1513 vs 쪽 폭 612pt) | 렌더 DPI·배율(200DPI 와 범위가 맞지만 근거는 코드 주석뿐) · 쪽마다 크기 · 회전 |
| `None` | 계보·입력 모름 | — | 전부 |

- frame 은 **기록된 메타데이터에서 복원**한다(`normalize.coordinate_space_of`): 파서 선언 → 아니면 `source=*.ai_parse.json` + `volume`(ai_parse 에 실제로 넣은 파일) 확장자. 추측이 아니다
- 🔴 **비교는 `Region.comparable_with()` 한 곳** — 같은 surface · **알려진** 같은 frame. `None == None` 은 비교 불가
- 층 2 `ParsedBlock.bbox` 는 **파서 원본 표현**이라 그대로 둔다. `Region` 은 정규화된 기하다
- ▲ `enrich.find_context` 의 `max_gap=120` 은 **frame 의존**이다 — 보편 거리 임계로 쓰지 않는다. R4(540 높이)에선 22%. 3f 에서 안 바꿨다(P0-5 부채)

### 2.5 page 가 **진짜** 필요한 곳 — 일반화하지 않는다

| 자리 | 왜 page 인가 |
|---|---|
| `BBox` (→ 3f `Region`) | 좌표는 어느 쪽 평면 위인지가 있어야 뜻이 있다 |
| `runners/golden_review.py` `render_pdf_pages` | PDF 물리 쪽을 이미지로 그린다 |
| 골든 **작성 도구** `golden_{build,brief,critic,review,material,migrate}` | 사람이 PDF 쪽을 보며 쓰는 입력 형식 `{"doc","page",…}` 자체다. 첫 HTML 골든이 필요해질 때 연다 — 골든 사본 재복사 금지 제약과 같이 다룬다 (사용자 결정 2026-09-28) |

작성 도구가 쪽 기반이어도 **조인은 일반화돼 있다** — `parser_fidelity.same_place()` 가 unit 없는 근거를 `page` 로 읽고, 쪽 없는 근거는 문서 수준으로 넓힌다.

---

## 3. 불변식

0. **모든 element 는 출처로 귀속된다. 모든 element 가 로컬 위치를 갖지는 않는다** (P-064).
   출처 = `document_id`(필수) + `Provenance.sources`(min_length=1) — **이미 코드로 강제돼 있다**(`element.py:96-106`).
   위치 없음은 **인용 정밀도**를 낮출 뿐, 정보 손실도 검색 부적격도 아니다
1. **존재하지 않는 위치를 합성하지 않는다.** page 없는 문서에 page 를 주지 않는다
2. **위치를 모르면 `None` 이다 — `page=1` 도 `unit="unknown"` 도 아니다.** unknown 과 첫 쪽은 다른 상태다
3. `index` 와 `ref` 는 독립이며 둘 다 보존한다. **`build.py:88-89` 의 "ref 가 있으면 page_no 를 비운다" 는 폐기하는 옛 계약이다** — 핫픽스로 따로 고치지 않고 3c 에서 이 계약으로 대체했다
4. 논리 위치(`Locator`)와 물리 영역(`Region`)을 분리한다
5. **downstream 은 `page_no`·`page_start` 를 직접 해석하지 않는다.** 표시는 `CitationRenderer` 하나를 거친다 (`builder.py:110` 의 `p.{...}` 같은 직접 포맷 금지)
6. **PDF 의 기존 ID·locator 는 migration 내내 바이트 동일하다** (§4)
7. **unit 은 그 층이 실제로 관측·생성한 위치 단위다** — 상위 층이 추론할 구조를 미리 가장하지 않는다 (parser `block` · structure `section` · chunk 범위)
8. **그릇 위치로 element 위치를 덮어쓰지 않는다** — element 는 블록 ref 를 쓴다. 문서 그릇의 `document` 가 element 로 내려오면 블록 위치가 뭉갠다
9. **`element_id` 꼬리(`e<n>`)는 문서 안에서 유일하다** — 기존 기계 규약(`chunkers/strategies/block.py`), 새 ID 형식도 이걸 깨면 안 된다 (실측 282→27 뭉개짐)

---

## 4. ID 정규화

지금: `f"{doc}::p{page_no}" + (f"::{ref}" if ref else "") + f"::e{serial}"` (`build.py:136`)

| locator | element_id | 기존 대비 |
|---|---|---|
| `index` 있음 (unit 무관) | `{doc}::p{index}[::{ref}]::e{n}` | **동일** — PDF·슬라이드 기존 ID 보존 |
| `index` 없음 | `{doc}::{unit}[::{ref}]::e{n}` | **바뀐다** — 지금은 가짜 `::p1::` |

- `index` 있는 경우에 unit 과 상관없이 `p` 접두어를 유지하는 건 **호환 때문이지 의미가 아니다.** 명시해 둔다
| `Locator` 없음 | `{doc}::e{n}` | 새 형태 |

- **`ref` 는 불투명 값이다. ID 에 넣을 때는 구분자 안전한 직렬화를 거친다** — raw ref 를 그대로 합성하지 않는다.
  **SHA-256 전체 hex**, 입력은 **ref 의 UTF-8 바이트 그대로** — 소문자화·strip·URL/유니코드 정규화 없음 (사용자 결정 2026-09-28)
- **ID 를 파싱하는 곳은 꼬리뿐이다** (실측 2026-09-28) — `block.py:70` · `record.py:84` 가 `split('::')[-1]` 로
  `e<n>` 만 쓴다. chunk_id 는 `{doc}::e<n>` 이라 **가운데(page·ref)가 바뀌어도 이 두 전략의 chunk_id 는 안 바뀐다**.
  `flow.py:78` · `chunkers/__init__.py:53` 은 `p{n}` 을 직접 쓴다 — 3d 대상
- **HTML·MD 의 ID 가 바뀌는 것은 의도된 변경이다.** 봉인할 기준선이 없다 (§6 선행 조사)

## 5. Citation

`LocatorRange | None → CitationRenderer → 문자열`. **`None` → 문서 수준으로 떨어진다**(문서 제목 · "위치 미상"). unit 별 규칙: `page`→`p.13` / `p.13-14` · `slide`→`slide 4` · `sheet`→`sheet <ref>` · `section`→`<ref>`.
모르는 unit → `{unit} {index or ref}` 로 **떨어지되 지어내지 않는다.**
DOM selector 를 그대로 보일지 heading 으로 바꿀지는 **이번 범위 밖**.

---

## 6. Migration — 단계마다 PDF 게이트

**모든 단계(3b~3f)의 통과 조건에 PDF 동일성을 건다.** 3e 한 번으로 미루지 않는다 — 3d(normalize)가 PDF 경로를 같이 지나가서, 3e 에서야 깨짐을 보면 어느 단계 탓인지 못 가른다.

> **PDF 게이트** = `embed --recipe mgmt-slides-v1` 새 `--index-run` → frozen R4 대비 element_id · chunk_id · input_hash · 벡터 sha256 · eval case 전 필드 동일 + 전체 테스트

**선행 조사 (2026-09-28 실측)**

| 코퍼스 | 원본 | 층 3 이후 산물 | 판정 |
|---|---|---|---|
| `corpus` | jpg 5 (슬라이드 쪽 이미지) | elements 180 · 색인 R2~R5 · 골든 12 | **PDF 게이트 대상** (frozen R4) |
| `corpus.econ` | pdf 1 | elements 280 · `index-R2` · `golden.jsonl` | 쪽 있는 포맷 — ID 불변 대상 |
| `corpus.kari` | **html 1** | **`parsed/` 만** — elements·색인·골든 없음 | **봉인할 HTML 기준선 없음.** 옛 parsed 는 `RawPage` 호환 입력으로 읽힌다 |
| `corpus.toy` | md 3 | 배포본 스모크용 | 기준선 아님 — `./run.sh toy` 가 다시 만든다 |

- 저장된 elements 는 둘 다 `ref` 0건 — 가운데 ref 가 든 ID 가 저장물에 없다
- 골든 `cases.migrated.jsonl` 12건 전부 `element_ids: []` — **골든은 element_id 를 참조하지 않는다.** 조인은 page 로 한다(3e 대상)
- 테스트 중 ID 를 하드코딩한 것은 `test_contract_smoke.py:89,113`(econ `::p7::`) — 쪽 있는 형태라 불변

| 단계 | 무엇 | 바뀌는 것 | 게이트 |
|---|---|---|---|
| **3a** | 이 문서 | 코드 0 | 합의 |
| **3b** | `Locator` · `LocatorRange` 타입 신설. `SourceLocator` 에 `unit` 추가 — **기본값 `"page"`** 로 기존 골든 JSON 이 그대로 읽힌다 (골든 사본 재복사 금지 제약 때문) · `ContextChunk` 가 `LocatorRange` 를 갖는다 | 타입 · 소비자 2곳 | PDF + 골든 전량 로드 |
| **3c** | HTML·MD 가 `RawUnit` 직접 · 가짜 page 1 제거 · `OutlineEntry.locator` · Databricks bbox 없음 → 위치 없음 | 파서 | PDF + HTML toy 가 층 2~4 통과 |
| **3d** | normalize 가 `RawUnit` 만 받음 · `page_no` 무조건 복사 제거 · `_has_location` 폐기 · `CitationRenderer`(`page` 는 시작 쪽만 `p.N` — PDF 동일) · 위치 없는 element 의 범위 계산(`span_of`)·정렬·버킷(`resolver.py:149` · `adjacent_merge`) · **locator coverage 계측** | 변환·인용 | PDF + HTML 인용에 `p.` 없음 + coverage 가 artifact 에 찍힘 |
| **3e** | 평가·러너의 `{"doc","page"}` dict → locator key · **구조 `Locator` enum 흡수**(3d 에서 옮김 — enum 밖 unit 은 이미 None 으로 떨어져 급하지 않다) | 소비자 ~20곳 + 구조 14곳 | PDF |
| **3f** | `BBox` → `Region(coordinate_space)` | 좌표 | PDF (bbox 조인 포함) |

### 3f — `BBox` → `Region` (사용자 합의 2026-09-28)

이름 바꾸기가 아니다. 지금 `BBox` 가 묶어 둔 **논리 위치(page)** 와 **물리 좌표**를 가른다.

**① 구현 전 좌표계 inventory** — producer 마다 **사실로 확인한 것만** 적는다:
값 생성자 · 단위 · 원점 · x/y 축 방향 · 기준 surface · page 결합 이유 · consumer 가정(draw·join·crop) · frozen 직렬화.
- `page_no` 가 좌표의 **속성**인가, 좌표를 해석할 **surface 선택자**인가를 가른다 — 후자면 `Region.locator` 로 간다
- 🔴 좌표계를 확인하기 전에 `coordinate_space` 에 이름(`pdf_points` 등)을 붙이지 않는다. 거대한 `CoordinateSpace` 타입은 설계하지 않는다 — 확인한 사실만 문서화

**② 목표** — `BBox(page_no + coords)` → `Region(locator + coordinate_space + coords)`. 저장된 옛 `BBox` JSON 은 **어댑터로 읽는다**(직렬화를 당장 안 바꿔도 된다 — PDF 바이트 동일 유지)

**③ 범위 밖** — crop 일반화 · 좌표 변환 · multi-region element · Asset 처리(P0-5)

**④ 종료 조건**
- `BBox` 가 canonical runtime geometry 계약이 아니다
- geometry consumer 는 `Region` 을 읽는다 · page 가 필요한 consumer 는 `Region.locator` 로 얻는다
- 모르는 좌표계를 추측하지 않는다
- frozen PDF R4 벡터·eval·컨텍스트 불변
- 필요한 곳의 옛 직렬화 artifact 는 계속 읽힌다

### P0-3 종료 audit

남은 `RawPage` · `page_no` · `BBox` · `"page"` 사용처를 전부 분류한다:
- **LEGITIMATE** — 실제로 PDF 쪽을 뜻한다
- **COMPATIBILITY** — 옛 artifact·API 때문에 남았다
- **MISLEADING** — 쪽이 아닌데 이름만 page 다

🔴 **P0-3 종료 조건 = MISLEADING 0.** 후보: `indexes/memory.py:93` · `embed_run.py:311` 진단 detail · `parsing_qa` 의 `pages`·`min_pages`(코퍼스 선언이 읽는 이름).
**결과 (2026-09-28) — ✅ MISLEADING 0 · P0-3 종료.** 모집단 `rag/`+`runners/` 비테스트 `.py` 181개(제외 `rag/tests` 54) ·
처음 MISLEADING 10 + 재대조에서 1(`parsing_qa` checked 라벨) → 전부 수정(표시는 `format_location`, 문구는 "소스 단위", frozen id 두 곳은 주석만).
`failed_pages` 는 이름 유지 + 옛 이름 주석(COMPATIBILITY). `misread_audit.py` 의 `page_id` 는 **정상** — 인덱스로만 쓰고 표시에서 +1(`found.append(... pg + 1 ...)`), PDF 전용(LEGITIMATE).
상세 분류는 `log/2026-09-28-pan-rag-v14.md` 재개 §6~8.

종료 한 문장: *문서 위치와 물리 좌표가 page 중심 암묵 계약에서 `RawUnit → Locator/Span → Region` 명시 계약으로 전환됐고, PDF 기존 동작은 보존됐다.*

## 7. 위치 없음 — 받되 잰다 (P-064)

**결정됨** — 위치 없는 element 를 **받는다.** 거부+회계(내 초안)는 인용 정밀도 문제를 **검색 정보 손실**로 바꾼다 — 다른 실패다.

- **`NO_LOCATOR` 는 P0-1 outcome 이 아니다.** `NO_SEARCH_PATH` = 검색할 표현이 없다 / 위치 없음 = 검색 ✅ · 세부 인용 ▲. 섞지 않는다
- **대신 반드시 잰다** — parse/normalize artifact 에 `locator coverage` 를 남긴다:
  `exact`(index 있음) · `partial`(ref 만) · `none`. 임계는 **코퍼스별** 설정(PDF 는 `none > 0` 이면 WARN/FAIL 가능 · HTML 은 일부 허용 · plain text 는 문서 수준만으로 정상).
  구체 자리(parsing_qa 게이트냐 별도 리포트냐) — **(미확정)**, 3d 에서
- ▲ Databricks 에서 bbox 없는 element 가 실제로 몇 건인지 — **(미확정)**. coverage 계측이 생기면 나온다
- ▲ 골든 `SourceLocator` 의 "최소 하나" 규칙은 **유지**한다 — 사람이 쓴 정답 근거는 위치를 가져야 채점·원본 대조가 된다. 문서 수준 근거가 필요해지면 그때 푼다

## 8. 이번 범위가 아닌 것

PPTX·XLSX 파서 추가 · Asset(P0-5) · Parser Fusion(P0-4) · TableData(P0-6) · DOM selector 의 사람용 표시.
**"새 문서 타입을 받을 수 있는 위치 계약"까지만.**
