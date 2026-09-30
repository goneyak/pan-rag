# 파싱 트랙 — Parser Recipe Factory 설계 재료

> 2026-09-15 · **설계 재료이지 결정이 아니다.** 결정은 `DECISIONS.md`, 순서는 `PLAN.md` 가 정본.
> 이 문서는 ① 외부에서 받은 전략 ② 그에 대한 **이 프로젝트 기준 검토** ③ 읽을 논문 목록을 담는다.
> 🔴 **아직 하나도 측정하지 않았다** — 전부 가설이다.

## 1. 목표 — 최고의 파서 하나가 아니라 Recipe

```
문서 포맷 × element type × 파싱 품질  →  최적 파서 조합
```

원하는 최종 산출물은 순위표가 아니라 이런 형태다.
```
PDF prose        → Docling            PPTX text  → python-pptx
PDF complex table→ MinerU             PPTX chart → VLM
PDF chart        → VLM                DOCX       → python-docx
Scanned PDF      → PaddleOCR          XLSX       → openpyxl
파싱 확신도 낮음  → page-level VLM fallback
```

## 2. 아키텍처 — element 가 본선, page 는 안전망

```
Raw Document → Format Adapter → Base Parser → Element Detection
                                                    ↓
                                          Type-aware Processing
              text 그대로 · table repair · figure/chart VLM · scan OCR · equation · footnote linkage
                                                    ↓
                                             Quality Gate
                                          PASS ──┐  FAIL/PARTIAL ──→ page-level fallback
                                                 ↓                          ↓
                                                    Fusion  ←───────────────┘
                                                       ↓
                                              NormalizedElement[]
```

🔴 **Element processing 이 기본 경로이고 page routing 은 실패 복구용이다.**
page 를 본선에 놓으면 멀쩡한 요소까지 다시 처리한다.

▲ MinerU2.5 를 반영해 한 단계 더: **싼 전역 이해 → 표적 고해상도 처리**
```
Stage 1 Global Parse         저해상도 전체 페이지로 레이아웃만
Stage 2 Targeted Enrichment  필요한 영역만 원본 해상도로 crop 재처리
Stage 3 Escalation           품질 게이트 실패 시 페이지 단위 재처리
```

## 3. 파서 5계열 — 같은 "파서" 로 취급하면 안 된다

| Track | 역할 | 후보 |
|---|---|---|
| **A. Native** | 원본 구조 최소 손실 | PyMuPDF · python-docx · python-pptx · openpyxl · HWP/HWPX native |
| **B. General Document Parser** | layout·table·reading order 종합 | Docling · MinerU · Marker · Unstructured |
| **C. Document Vision / OCR** | 스캔·표·수식·차트 | PaddleOCR PP-StructureV3 · Surya · olmOCR |
| **D. VLM** | 그림·차트·복잡한 시각 의미 | Qwen3-VL · Gemini |
| **E. Managed** | 상용 비교군 | Databricks · LlamaParse · Reducto · Azure/Google/AWS Document AI |

**Native 는 없애지 않는다** — `heading`·`style`·`cell`·`formula`·`relationship` 은
Markdown 변환에서 잃는다. baseline + provenance 출처 역할.

## 4. 🔴 이 프로젝트 기준 검토 — 조건 다섯

받은 전략은 방향이 맞다. 다만 **순서를 그대로 따르면 10개를 돌려놓고
"Docling 이 좋아 보인다" 로 끝난다.** 아래는 이 프로젝트의 실측·결정에 비춘 조건이다.

### ① ~~파서를 꽂기 전에 `Locator` 가 먼저다~~ — **해소됐다** `[2026-09-28 실측]`

🔴 **아래 진단은 낡았다. 다시 하지 않는다.** `NormalizedElement.page_no` 와 `Chunk.Span.page_start/end`
는 지금 **`int | None`** 이고 `unit: str = "page"`(`page|slide|sheet|turn|node|…`)가 뜻을 준다.
검증은 *"`page_no`·`ref` 중 최소 하나"* 로 바뀌었다 (P-003). 실측: `Span(unit='slide', 3, 3)` ·
`Span(unit='sheet', external_ref='Sheet1!A1:D9')` **둘 다 통과**하고, `unit` 을 `page` 로 못박는 코드는
**없다**(`build_elements(..., unit=...)` 도 인자로 받는다).
⇒ **§5 착수 순서의 1번은 이미 끝난 일이다.** PPTX 지원에 남은 것은 **프로파일러 1개 + 파서 1개**다.
▲ 그 뒤 **포맷 결합 13건**(`./run.sh coupling`)이 실제로 무는지는 **안 재봤다.**

<details><summary>낡은 진단 (기록으로 남긴다)</summary>


전략의 핵심이 *"동일한 `NormalizedElement` 계약 아래 꽂는다"* 인데 **지금 그 계약이
PPTX·XLSX·HWP 를 담지 못한다**: `NormalizedElement.page_no: Field(ge=1)` ·
`Chunk.span.page_start/end: Field(ge=1)` 가 **필수**다.
⇒ 어댑터를 열 개 만들어도 **꽂을 자리가 없다.** `Locator` 추상화가 선행한다.

</details>

### ② 후보 10개는 조합 폭발 — 그리고 평가가 없다
`PLAN.md` §2 제약 ②: *"8축 × 3~5옵션 = 6,561~390,625 조합 · 색인 1벌 3시간.
⇒ **가능한 후보 생성이 아니라 불가능한 후보 제거**가 설계 중심"*.
여기에 **포맷 × element type** 이 곱해진다.
⇒ **파싱 골든셋 → 후보 3개 → 확장** 순으로 뒤집는다.

### ③ Chart 구조화는 유형별로 가능/불가가 갈린다 — 이미 측정했다
`{"series":[{"name":"순수출","value":0.2}]}` 형태는 **항목형(막대·파이)에서만** 나온다.
**D-040 이 실측으로 판정**: *"차트 보강은 **항목형만** 가능. 전수 변환 보류"*.
추세선·분포 차트는 VLM 이 값을 **지어낸다** ⇒ 그럴듯한 오답이 근거로 색인된다.
**차트를 유형으로 먼저 가르고 구조화 가능한 것만 구조화한다.**

### ④ Fusion 이 Recipe 의 본체인데 전략에 한 줄뿐이다
같은 요소를 두 파서가 다르게 읽으면 누가 이기나 — 신뢰도(척도가 다르다)? 다수결(2개면 불가)?
타입별 우선순위(그게 Recipe 인데 정하려면 또 골든셋)?
이 프로젝트는 그래서 **합치지 않고 두 벌을 따로 색인해 비교**했다(D-005).
겁이 나서가 아니라 **Fusion 규칙을 정할 근거가 없었기 때문**이다.

### ⑤ 비용 축이 빠져 있다
*"PDF chart → VLM"* 은 이 코퍼스에서 **차트 943개 = VLM 943회**다.
D-040 이 전수 변환을 보류한 이유가 그것. Recipe 가 *"정확도 최고"* 로 뽑히면
**돌릴 수 없는 Recipe** 가 나온다 ⇒ **비용·지연이 1급 기준**이어야 한다
(`PLAN.md` 코어 5축에 `Cost-aware Optimizer` 가 이미 있다).

## 5. 착수 순서 (검토 반영)

| # | 무엇 | 왜 |
|---|---|---|
| ~~1~~ | ~~**`Locator` 범용화**~~ **끝났다** `[09-28]` | 계약이 `unit`+정수순번으로 이미 일반화됐다 (§4① · P-003) |
| 2 | **파싱 골든셋** | **평가 없이 비교하면 "좋아 보인다" 로 끝난다** |
| 3 | **후보 3개** — native + Docling + vision 1 | 10개는 pruner 없이 못 돈다 |
| 4 | **Fusion 정책** | 여기서 Recipe 의 뼈대가 나온다 |
| 5 | 확장 (MinerU·Marker·OCR·VLM·managed) | 위 넷이 돌 때 |

▲ **현재 코퍼스에서 파서는 병목이 아니다** — 오독 **0.85%** 실측. 진짜 병목은
**차트 판독 18.3%** 와 검색이다. ⇒ 파싱 트랙은 **다른 포맷의 두 번째 코퍼스**가 올 때 값어치가 생긴다.

## 6. 파싱 골든셋 — 이 프로젝트에 이미 씨앗이 있다

| 기존 | 무엇을 이미 재나 |
|---|---|
| `span_audit.py` | gold span 이 파싱 결과에 실재하는지 **전수 대조** |
| `misread_audit.py` | 글자 단위 **오독** (0.85% 실측) |
| `section_match_audit.py` | 문서 구조가 본문에 **붙는지** · 한국어 임계값 |

**이 셋을 파싱 골든셋으로 승격**하고 아래 축을 더한다.

```
ParserEvaluationResult
  text_accuracy          normalized edit distance
  layout_accuracy        mAP / mAR
  reading_order_accuracy
  table_structure        TEDS
  figure_detection_recall
  formula_accuracy
  ──────────────────────────────
  gold_evidence_coverage      ← RAG downstream
  retrieval_hit@k · MRR
```

🔴 **두 층을 같이 본다.** *"Parser A text 95 / B 94"* 로 끝내면 안 되고
*"A → Hit@5 81% / B → Hit@5 88%"* 까지 봐야 한다 (M3DocDep 의 근거).

**표는 세 단계로 나눠 잰다** (PubTables-1M): `detection` / `structure recognition` /
`functional analysis(header·key·value)`. 지금 이 프로젝트는 *"표를 찾았다"* 와
*"표를 정확히 읽었다"* 를 뭉쳐서 보고 있다.

## 7. 논문 — 읽는 순서

| # | 논문 | 볼 포인트 | 링크 |
|---|---|---|---|
| 1 | **OmniDocBench** (CVPR 2025) | **파서를 어떻게 평가할지.** text/table/formula/layout/reading order 를 **따로** 잰다. 1,651 PDF · 10 문서유형 · block/span + reading-order annotation. repo 가 Docling·Marker·MinerU·Unstructured·PP-StructureV3·olmOCR·Qwen-VL·Gemini·Mistral 을 같은 벤치에서 평가 — **후보군 고르기에도 유용** | arxiv.org/abs/2412.07626 · github.com/opendatalab/OmniDocBench |
| 2 | **MinerU2.5** (2025) | `저해상도 전역 layout → 필요한 영역 crop → 원본 해상도 local recognition`. **coarse-to-fine** | arxiv.org/abs/2509.22186 |
| 3 | **M3DocDep** (CVPR 2026) | 파싱을 **RAG chunking·retrieval nDCG·QA 까지** 연결해 평가. 이 프로젝트에 가장 직접적 | openaccess.thecvf.com — Shin et al. |
| 4 | **Docling Technical Report** (2024) | 실제 modular parser **소프트웨어 아키텍처**. `ParsedArtifact → NormalizedElement` 설계와 비교용 | arxiv.org/abs/2408.09869 |
| 5 | **olmOCR** (2025) | VLM 을 parser 로 — PDF → natural reading order 의 linearized structured text | arxiv.org/abs/2502.18443 |
| 6 | **DocLayNet** (2022) | element taxonomy · layout detection. 🔴 **scientific paper 기준 taxonomy 는 enterprise 문서에서 깨진다** | arxiv.org/abs/2206.01062 |
| 7 | **PubTables-1M** (CVPR 2022) | 표를 text 가 아니라 **구조**로. detection / structure / functional 3단 | openaccess.thecvf.com CVPR2022 — Smock et al. |
| 8 | **DePlot** (2022/23) + ChartQA | chart → **중간 table representation** → LLM. description 으로 바로 가지 않는다 | arxiv.org/abs/2212.10505 · aclanthology 2022.findings-acl.177 |
| 9 | Donut / Nougat / Pix2Struct | OCR-free · end-to-end visual parsing 계열의 철학 | 2111.15664 · 2308.13418 · PMLR v202 lee23g |

**1~5 만 읽어도 아키텍처에 바로 영향을 준다.**

## 8. 흐름 — 세대 변화

```
1세대   PDF → OCR → Text
2세대   PDF → Layout Detection → {text · table · figure · formula} → 전문 모델 → Fusion
3세대   Document → 전역 layout 이해 → 영역 선택 → 원본 해상도 표적 처리
        → 구조화 표현 → document hierarchy → RAG
```
MinerU2.5 의 coarse-to-fine · OmniDocBench 의 element-level 평가 ·
M3DocDep 의 hierarchy→RAG 연결이 3세대를 가리킨다.
