# P0-1 — `IndexCandidate` 계약 설계

> 2026-09-28 · **설계 고정용. 코드는 이 문서가 합의된 뒤에 건드린다.**
> 규칙은 `RUNBOOK.md` §3·§5 · 결정은 `DECISIONS.md` · 경위는 `FIELD-NOTES.md` §3.

**한 문장** — **`IndexCandidate` 없이는 색인하지 않는다.** 색인 입력의 단일 진입점을 만든다.

**지금 (실측 2026-09-28)**

```
Chunk ──▶ embed_run ──▶ MemoryDenseIndex.plan()  ──▶ Embedding ──▶ Index
                          └─ len(content) > max_chars 한 줄만 본다
```

`DescriptionEnricher`·`RulesEligibility` 는 **정의·테스트·`runners/loss.py`(진단)에서만** 불린다.
⇒ **색인 시점 적격성이 계약으로 집행되지 않는다.**

**목표**

```
Chunk ──▶ Representation[] ──▶ Eligibility ──┬─ INDEXABLE ──▶ IndexCandidate[] ──▶ Embed ──▶ Index
                                             ├─ EXCLUDED_BY_RULE ─┐
                                             ├─ NO_SEARCH_PATH ───┤──▶ audit artifact (candidate 없음)
                                             └─ ERROR ────────────┘
```

---

## 1. 🔴 먼저 — 세 계약 중 둘은 이미 있다

**새로 세 개를 만들지 않는다.** 이 저장소는 *"정본이 둘이면 곧 셋이 된다"* 를 명시적으로 경계한다.

| 리뷰 제안 | 이 저장소의 현물 | 판정 |
|---|---|---|
| `Representation` | **`ChunkRepresentation`** (`rag/schema/representation.py`) | ✅ **있다.** 확장만 |
| `EligibilityDecision` | **`ChunkEligibility`** + `EligibilityOutcome` | ✅ **있다.** 확장만 |
| `IndexCandidate` | — | 🔴 **없다. 이것만 신설한다** |

`ChunkRepresentation` 이 이미 든 것 — `chunk_id` · `representation_id`(`<chunk_id>::rep::<kind>`) ·
`kind` · `text`(min_length=1) · `generated` · `generated_by` · **`source_element_ids`**(인용이 가리킬 자리) ·
`enricher_id` · `enricher_version` · `config_hash`.

`ChunkEligibility` 가 이미 든 것 — `chunk_id` · `representation_id`(`None` = 청크 본문 판정) ·
`outcome` · **`reason`(필수)** · `eligibility_id` · `eligibility_version`.

⇒ 리뷰 제안 중 **실제로 없는 것은 `reason_code`(기계가 읽는 사유 코드) 하나**다.
지금은 `outcome`(enum) + `reason`(자유 문자열)로 갈려 있고, **사유 문자열을 파싱하지 않는다**는
규율이 스키마 주석에 이미 박혀 있다.

---

## 2. 🔴 판정을 3값으로 축소하면 실측으로 얻은 구분이 사라진다

리뷰 제안은 `INDEX / EXCLUDE / ERROR` 다. 현물은 **셋이지만 다른 셋**이다.

| `EligibilityOutcome` | 뜻 | candidate | 게이트 |
|---|---|---|---|
| `INDEXABLE` | 색인한다 | **생성** | — |
| `EXCLUDED_BY_RULE` | 규칙으로 뺀다 — **설계대로다** | 생성 안 함 | 통과 |
| `NO_SEARCH_PATH` | 🔴 뺀 게 아니라 **못 찾게 된 것** | 생성 안 함 | **실패** |

🔴 **이 구분은 사고에서 나왔다** `[실측 2026-09-17]` — `indexable=False` 를 한 수로 세니
*"규칙으로 일부러 뺀 것"*(머리말·꼬리말 56개)과 *"못 찾게 된 것"*(도표 7개)이 뭉개져
**리포트가 56개를 손실이라고 불렀다.** 둘은 정반대다.

⇒ **리뷰의 `EXCLUDE` 를 그대로 받으면 그 사고로 되돌아간다.**
대신 **`EXCLUDE` 를 두 값으로 유지하고 `ERROR` 를 신설한다.**

```
INDEXABLE          → candidate 생성
EXCLUDED_BY_RULE   → candidate 없음 · 게이트 통과   (설계대로)
NO_SEARCH_PATH     → candidate 없음 · 게이트 실패   (결함)
ERROR (신설)       → candidate 없음 · 게이트 실패   (판정 자체가 실패)
판정 없음          → 🔴 색인 불가 (fail-closed)
```

`ERROR` 가 필요한 이유 — 지금은 **판정기가 터진 것**과 *"뺐다"* 가 구분되지 않는다.
`missing_dist()` 에서 같은 실수를 이미 한 번 잡았다(P-059): *"의존성 문제가 아닌 실패"* 를
가르지 않으면 **진짜 결함이 "설치하면 된다" 로 덮인다.**

---

## 3. `IndexCandidate` — 최소 계약

```python
class IndexCandidate(StrictModel):
    candidate_id: str          # 결정적. §4 참조
    chunk_id: str
    representation_id: str     # 🔴 필수 — 본문도 표현으로 감싼다 (§6 Phase 1)
    representation_kind: str    # §5 참조 (enum ↔ str 은 미결)

    content: str = Field(min_length=1)
    # 🔴 빈 내용을 candidate 로 만들지 않는다. 그건 EligibilityOutcome 이 가를 일이다

    source_kind: Literal["source", "generated", "derived"]
    # `ChunkRepresentation.generated` 에서 파생된다 — 손으로 다시 정하지 않는다

    source_element_ids: list[str] = Field(min_length=1)
    # 🔴 **인용이 돌아갈 자리.** 생성문이 검색에 걸려도 인용은 원본 element 를 가리킨다.
    # 이름을 `ChunkRepresentation` 과 **같게 둔다** — 같은 것을 두 이름으로 부르지 않는다

    locator_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)   # §7 — 여기서 해석하지 않는다

    representation_version: str      # enricher_version 이 올라온다
    content_sha256: str

    eligibility_id: str              # 🔴 **어느 판정이 이 candidate 를 통과시켰나**
    eligibility_version: str
```

**`eligibility_id`·`eligibility_version` 을 candidate 에 싣는 이유** — *"판정을 거쳤다"* 를
**candidate 자신이 증명해야** 한다. 없으면 *"eligibility 없이 index 진입 불가"* 를
런타임 검사로만 지킬 수 있고, 그건 다시 감사다.

🔴 **`eligible: bool` 필드를 두지 않는다.** candidate 의 **존재 자체가 허용 표시**다.

---

## 4. `candidate_id` 는 결정적이어야 한다 — 다만 정본이 둘이 되지 않게

리뷰 제안대로 `hash(chunk_id + representation_id + representation_version + content_sha256)`.

▲ **그런데 이 저장소엔 이미 캐시 identity 가 있다** — 임베딩 레코드가
`cache_key` · `input_hash` · `input_source` · `embedder_id` · `embedder_version` · `model_digest` 를 든다.

⇒ **둘의 경계를 먼저 정한다.**

| 축 | 무엇을 식별하나 | 바뀌면 |
|---|---|---|
| `candidate_id` | **무엇을 색인하려 하나** (모델 무관) | 재임베딩 대상 판정 · retire 대상 |
| `cache_key`·`input_hash` | **어느 모델로 무엇을 임베딩했나** | 캐시 히트 여부 |

🔴 **`candidate_id` 에 모델 축을 넣지 않는다.** 넣으면 *"표현이 바뀌었나"* 와
*"모델이 바뀌었나"* 가 한 수에 뭉개진다 — 2절과 같은 종류의 사고다.

---

## 5. ◐ 미결 — `representation_kind` 를 enum 으로 둘까 str 로 열까

**리뷰는 `str` + registry 를 권한다.** 근거가 이 저장소에도 있다:
`RepresentationKind` 주석이 *"`schema/index.py` 에 같은 이름의 Enum 이 있다 …
🔴 **값을 늘릴 때는 둘 다 늘린다**"* 라고 적고 있다 — **이미 두 곳을 손으로 맞추는 결합이다.**

**반대편 근거** — enum 멤버에 **불변식이 걸려 있다**: `_MUST_BE_GENERATED =
(DESCRIPTION, SUMMARY, QUESTION)` 가 *"정의상 생성물인 것이 원문인 척하지 못하게"* 막는다.
`str` 로 열면 **그 집행을 registry 가 가져가야** 하고, 안 옮기면 게이트가 조용히 빈다.

**권고 — P0-1 에서 바꾸지 않는다.** 이유 셋.
① P0-1 의 목적은 *"색인 입력의 단일 진입점"* 이고 kind 축은 그 축이 아니다.
② 바꾸면 `schema/index.py` 까지 번져 **회귀 표면이 P0-1 밖으로 넓어진다.**
③ 리뷰도 *"P0-1 은 오직 색인 진입점"* 으로 범위를 그었다.
⇒ **`IndexCandidate.representation_kind` 는 `str` 로 받되**(candidate 가 kind 를 판정하지 않으므로)
**`ChunkRepresentation.kind` 는 enum 을 유지**하고, 전환은 별 항목으로 남긴다. **판단은 사용자 결단.**

---

## 6. 마이그레이션 — 2단계. 첫 단계에서 수치가 바뀌지 않아야 한다

**Phase 1 — 기존 동작을 새 계약에 태운다 (표현을 늘리지 않는다)**

```
Chunk.content ──▶ ChunkRepresentation(kind=RAW, generated=False) ──▶ RulesEligibility
                                                                   └─ INDEXABLE ──▶ IndexCandidate
```

- `embed_run` 이 `Chunk[]` 대신 `IndexCandidate[]` 를 받는다
- 🔴 **이 단계의 인수조건은 "아무것도 달라지지 않는 것"** 이다 — 같은 청크 집합이
  같은 순서로 색인되고 `R4` 12/12 · MRR 0.8083 이 **불변**이어야 한다
- ▲ 예외 하나 — `plan()` 의 `len>max_chars` 제외 1건(표 3,272자)을 어디로 옮기느냐에 따라
  **색인 카디널리티가 바뀐다.** §8 참조

**Phase 2 — 생성 표현을 배선한다**

```
DescriptionEnricher ──▶ ChunkRepresentation(kind=DESCRIPTION, generated=True) ──▶ …
```

- 🔴 **이 코퍼스에서는 효과가 안 보일 것이다** — figure 7개가 **전부 `content_raw` 를 갖는다.**
  증상은 **TMKR 쪽**이다(figure 71개가 **전부 빈다**). §9 참조

---

## 7. `metadata` 는 이번 단계에서 해석하지 않는다

`dict[str, Any]` 로 통과시킨다. 🔴 **`base_n`·`metric_basis`·`multi_response` 를
코어 필드로 올리지 않는다** — 그건 **P0-7 `Attribute`** 가 할 일이고, 지금 올리면
다음 코퍼스에서 `contract_party`·`effective_date` 를 또 올리게 된다 (C-1 이 적어둔 층위 판단과 같다).

---

## 8. ◐ 미결 — `plan()` 의 제외를 어디로 옮기나

리뷰의 역할 분리가 맞다.

| 층 | 판정하는 것 |
|---|---|
| Eligibility | *"이 표현을 색인 대상으로 볼 것인가"* — 본문 없음 · 규칙 제외 · 생성물 금지 |
| Index backend | *"이 backend 가 이 candidate 를 물리적으로 받을 수 있는가"* — payload 상한 · 차원 · 메타 타입 |

⇒ `len(content) > max_chars` 는 **backend 검증**이다. `plan()` 에 남는 게 맞다.

🔴 **다만 공짜가 아니다** — 지금 `excluded.jsonl` 1건(표 3,272자 > 2,048)은
**R4 채택 구성의 관측값으로 HANDOFF 에 기록돼 있다.** 두 층이 갈리면
*"적격했는데 backend 가 거부한 것"* 이 새 범주로 생기고, **그건 지금 어디에도 안 세어진다.**
⇒ **`IndexCandidate` 가 만들어졌는데 색인에 못 들어간 건수를 별도로 보고해야 한다.**
안 그러면 *"candidate 수 = 색인 수"* 인수조건이 조용히 깨진다. **판단은 사용자 결단.**

---

## 9. 인수조건 — 🔴 "회귀 0" 을 "효과 확인" 으로 읽지 않는다

| 검사 | 기대 | 어떻게 재나 |
|---|---|---|
| embed runner 가 `Chunk[]` 직접 소비 | **불가** | 타입 계약 + 테스트 |
| eligibility 없이 index 진입 | **불가** | `IndexCandidate` 가 `eligibility_id` 를 **필수로** 든다 |
| `EXCLUDED_BY_RULE`·`NO_SEARCH_PATH`·`ERROR` | candidate **0** | 판정별 카디널리티 |
| `INDEXABLE` | candidate 생성 | 1:1 |
| 같은 입력 재실행 | `candidate_id` **동일** | 결정성 테스트 |
| 생성 표현 | `source_element_ids` **비지 않음** | 스키마가 강제(`min_length=1`) |
| 빈 `content` | candidate 생성 **불가** | 스키마가 강제(`min_length=1`) |
| candidate 수 ↔ 색인 수 | 일치, **또는 backend 거부가 별도 보고** | §8 |
| 제외 사유 | audit artifact 에 남음 | `ChunkEligibility` 전건 저장 |
| 기존 text/table 검색 | **`R4` 12/12 · MRR 0.8083 불변** | 봉인 재실행 |

🔴 **그리고 이 줄을 인수조건에 같이 박는다** —

> **이 코퍼스에서 수치가 안 바뀌는 것은 P0-1 이 옳다는 증거가 아니다.**
> figure 7개가 전부 본문을 갖기 때문에 **적격성 적용 전후가 같게 나오는 게 정상**이다.
> 보증은 **회귀 테스트와 판정별 카디널리티**뿐이고, **실효는 TMKR 재실행에서 확인된다.**

같은 모양을 오늘 **세 번** 밟았다 — C-5·C-7·C-16 이 이 코퍼스에서 수치 전후 동일 ·
C-18 이 여기서 안 물림 · C-10 이 시험지 0건. **증상이 저쪽에만 있는 결함을
이쪽 수치로 판정하지 않는다.**

---

## 10. 이번 단계에서 하지 않는 것

`ResolvedRecipe`(P0-2) · `RawUnit`/`Locator`/`Region`(P0-3) · Parser Orchestrator·Fusion(P0-4) ·
Asset(P0-5) · `TableData`(P0-6) · `Attribute` 일반화(P0-7) · Query Planner(P0-8) ·
PPTX 파서 · 멀티모달 임베딩 · `RepresentationKind` 의 enum→str 전환(§5).

---

## 11. 결정 (2026-09-28 · 리뷰 합의)

| # | 무엇 | 결정 |
|---|---|---|
| 1 | `representation_kind` enum ↔ str | **enum 유지.** P0-1 에서 안 건드린다 |
| 2 | backend 거부를 별도 회계 | 🔴 **반드시 분리한다** — §12 |
| 3 | `reason_code` 추가 | **보류.** `outcome` 이 이미 기계 판정이다 |

**1번의 부채는 backlog 에 남긴다** — *representation kind extensibility debt: enum 과
generated-policy(`_MUST_BE_GENERATED`)가 결합돼 있어 **새 표현을 넣으려면 두 곳을 고쳐야 한다**
(`schema/representation.py` · `schema/index.py`).* plugin/registry 일반화 때 푼다.

**3번의 단서** — 🔴 **`ERROR` 만은 사람이 읽는 문자열 하나로 묻히지 않게 한다.**
최소 `outcome=ERROR` + `eligibility_id` + `eligibility_version` + `reason` 을 같이 든다.
운영 로그에서 반복되는 error 가 보이면 그때 안정된 `reason_code` 를 도입한다.

---

## 12. 🔴 Backend 거부는 적격성과 **다른 질문**이다

| 층 | 묻는 것 |
|---|---|
| **Eligibility** | *"이 표현을 검색 대상으로 삼아도 되는가"* |
| **Backend validation** | *"이 backend 가 이 candidate 를 **물리적으로** 받을 수 있는가"* |

3,272자 표가 그 차이다 — **검색 가치는 있고**(`INDEXABLE`) `MemoryDenseIndex` 한도는 **넘는다**.
이걸 eligibility 의 `EXCLUDE` 로 만들면 **의미가 망가진다.**

```
ChunkRepresentation
        ↓
ChunkEligibility ──┬─ EXCLUDED_BY_RULE · NO_SEARCH_PATH · ERROR ──▶ audit (candidate 없음)
                   └─ INDEXABLE
                          ↓
                   IndexCandidate
                          ↓
                   BackendPlanDecision ──┬─ ACCEPTED ──▶ Embedding ──▶ Index
                                         ├─ REJECTED_BY_BACKEND
                                         └─ ERROR
```

⇒ `MemoryDenseIndex.plan()` 의 `max_chars` 판단은 **`BackendPlanDecision` 으로 옮긴다.**
`plan()` 에 남되 **적격성이 아니라 backend 수용 판정**으로 이름과 의미를 바꾼다.

---

## 13. 🔴 회계식 — 항상 성립해야 한다

```
representations
  = indexable + excluded_by_rule + no_search_path + eligibility_error

indexable
  = index_candidates

index_candidates
  = backend_accepted + backend_rejected + backend_error

backend_accepted
  = embedded = indexed          (정상 실행 기준)
```

**숫자는 코퍼스마다 다르지만 회계식 자체는 항상 맞아야 한다.**
이게 있으면 *"266개였는데 왜 색인엔 194개뿐이지"* 에
`71 NO_SEARCH_PATH · 1 backend reject · 194 indexed` 로 답할 수 있다.
⇒ **분모가 어디서 줄었는지 못 대는 상태를 없애는 것**이 P0-1 의 실질이다.

---

## 14. 🔴 판정 셋의 정의 — 문장으로 고정한다

2026-09-17 사고가 이 세 문장이 없어서 났다. **고칠 때 이 문장을 같이 고친다.**

- **`EXCLUDED_BY_RULE`** — 검색 가능한 표현이 **존재하는데** 명시적 정책에 의해 **의도적으로**
  색인에서 제외됐다. **손실이 아니다.** 게이트를 통과한다.
- **`NO_SEARCH_PATH`** — 원천 정보는 있을 수 있으나 **현재 파이프라인이 검색 가능한 표현을
  만들지 못한다.** 의도적 제외가 아니라 **capability gap** 이다. 게이트가 **실패**한다.
- **`ERROR`** — 적격성 판단을 **정상적으로 완료하지 못했다.** 🔴 **`EXCLUDED_BY_RULE` 이나
  `NO_SEARCH_PATH` 로 downgrade 하지 않는다.** 게이트가 실패한다.

---

## 15. Phase 1 인수조건 — 네 층. 🔴 수치 동일만으로 통과시키지 않는다

**A. 구조적 보증** — `embed_run` 이 `Chunk` 를 **직접 받을 수 없다.**
가능하면 시그니처가 `embed_run(candidates: list[IndexCandidate], ...)` 가 되게 한다. 테스트로 박는다.

**B. 판정 회계** — §13 의 첫 두 식이 성립한다.

**C. backend 회계** — §13 의 나머지 두 식이 성립한다.

**D. 검색 회귀** — `R4` 에서 Hit·Recall·MRR·**순위·회수된 id** 불변.
▲ **artifact 해시는 바뀌는 게 정상이다** — `IndexCandidate` artifact 와 lineage 가 는다.
🔴 ***"retrieval semantics 동일"* 과 *"artifact bytes 동일"* 을 혼동하지 않는다.**

🔴 **A~C 가 없으면 D 는 무의미하다** — 배선이 안 물려도 수치는 같게 나온다.

---

## 16. 두 코퍼스의 역할이 다르다

| 코퍼스 | 역할 | 기대 |
|---|---|---|
| 이 코퍼스(`R4`) | **regression** — 새 계약이 기존 정상 동작을 깼나 | **수치 불변** |
| TMKR | **effectiveness** — 잘못 들어가던 표현을 실제로 막나 | **카디널리티가 변한다** |

TMKR 에서 볼 것은 점수가 아니라 이것이다:

```
지금 색인에 들어가던 검색 경로 없는 figure 표현
      ↓ NO_SEARCH_PATH
IndexCandidate 생성 안 됨   ← 이 카디널리티 변화가 배선의 강한 증거다
```

▲ **TMKR 실행은 이 저장소의 일이 아니다** — 워크스페이스 규칙상 한 번에 한 프로젝트만 만진다.
`tmkr-ax` 로 넘긴다.
