# P0-7 — Attribute(의미·도메인 메타데이터) inventory · 계약 후보

> 2026-09-28 · **P0-7 inventory ✅ · 7a ✅(facets 정본 확정 · 필터 수정) · 7b ⏸ 파서 트랙 뒤.** 결정 P-066.
> 근거 로그 `log/2026-09-28-pan-rag-v14.md` 재개 2 · 사례 근거 `projects/tmkr-ax/knowledge/panrag-core-issues.md` C-1(읽기만)

**한 문장** — **새 `Attribute` 타입은 만들지 않는다. 이미 있는 `facets` 가 도메인 축의 정본이다(P-011).** P0-7 은 그 배관의 구멍을 막는 일이다.

---

## 1. 🔴 먼저 — 필요한 것은 이미 있다

P0-1·P0-3 과 같은 원칙: 새로 만들지 않고 있는 것을 정본으로 끌어올린다.

| 요구 | 현물 | 판정 |
|---|---|---|
| 이름이 열린 도메인 축 여러 개 | **`FacetedModel.facets: dict[str, str]`** (`rag/schema/document.py:25`) — 6개 클래스 상속(RawDocument·NormalizedElement·Chunk·RetrievalHit·GoldEvidence 등) | ✅ **있다.** 정본 |
| 옛 1급 축 | `edition` — `facets["edition"]` 과 **양방향 동기화**(점진 이행 중) | ✅ 별명 |
| 축 값 꺼내기 | `pipeline/runner.axis_value()` — facets 정본, 1급 필드는 fallback | ✅ 있다. **한 곳이 안 쓴다**(§3 ③) |
| 필터 선언 | `corpus/query_filters.yaml` `axes` · `rag/query/filters.py` | ✅ 있다(현 코퍼스 `axes: []`) |
| `filterable` 선언 | `rag/contract/experiment.py` · `IndexedChunk.filterable` | ▲ 선언만, 배선 없음 |

## 2. 3분류 — 무엇이 Attribute 인가

| 분류 | 키 (실측) | Attribute? |
|---|---|---|
| CORE-PROVENANCE | `parsed_path`·`dbx_*`·`parser_config`·`vendor_ref`·`row_index`·`refiners`·`over_max_*`·`context_element_count` | ❌ |
| STRUCTURE-LOCATION | `ref`·`order`·`tag`·`context_scope`·`lane`·`section_path` | ❌ (P-064·065) |
| **SEMANTIC-DOMAIN** | `facets[*]` · `valid_from`·`valid_until`·`doc_type`·`publisher` | ✅ **P0-7 대상** |
| BORDER | `edition` — 계약상 의미 축인데 **R4 실물은 문서 id 를 담는다**(골드 13/13 `m2026-07`, `eval_run.py:144`) · `confidence`·`description`(파서 산물) | 이번엔 안 건드림 |

🔴 **carrier 는 자유 dict 13종 + `facets` 1종.** `metadata`·`extra`·`detail`·`raw_meta` 는 **CORE·STRUCTURE 용**이다 — 도메인 값을 거기 두면 필터·검색에 안 닿는다(TMKR C-1 이 그 사례).

## 3. 구멍 — 도메인 값이 어디서 끊기나 (실측)

| # | 경계 | 지금 | 결과 |
|---|---|---|---|
| ① | 층 2 → 3 | `build_elements` 는 **문서** facets 만 복사(`build.py:230`). 블록 단위 도메인 값을 실을 자리가 없다(`extra` 는 `ref`·`confidence`·`description` 만 옮김) | 표 하나의 Base·N·연도·단위(TMKR C-1)가 **층 3 에서 증발** — 우회로 본문에 실었다(필터 불가) |
| ② | 층 3 → 4 | 여러 element 를 묶은 청크는 **첫 element 의 facets 만**(`flow.py:88`·`recursive.py:126`·`whole.py:56`) | element 끼리 값이 다르면 **조용히 첫 값** |
| ③ | 필터 | `retrievers/filtered.py:51` 이 `getattr` 만 — `axis_value` 안 씀 | facets 에만 있는 축은 hard 필터에서 **전부 탈락**(코드 읽기 · 미실행) |
| ④ | 4 → 색인 | `IndexCandidate.metadata` 항상 `{}` · embedding_results 에 칸 없음 | 검색 결과(`RetrievalHit`)엔 **facets 가 청크에서 직접** 간다 — 막히지 않는다 |

## 4. frozen 영향 — 없음(조건부)

- 임베딩 입력 = `compose()`(section_path 헤더 + 맥락 + 본문) — **facets 는 안 들어간다**
- `input_hash`·`build_hash` 에 metadata·facets 없음 · frozen 3파일에 facets·edition 없음
- ⇒ **facets 를 compose·document_prefix 에 넣지 않는 한** R4 게이트에 안 걸린다. R4 element facets 는 비어 있다

## 5. 계약 (P-066 — 사용자 결정 2026-09-28)

**확정 (7a)**
1. **도메인 메타데이터의 정본은 `facets` 다.** 새 `Attribute` 타입을 만들지 않는다 — 만들면 정본이 둘이 된다
2. **값 타입은 `dict[str, str]`.** 타입 있는 값(int·기간·list·raw/normalized)은 pan-rag 에서 필요가 **실측될 때** 연다
3. **축 값은 `axis_value()` 로 꺼낸다** — facets 정본, 1급 필드(`edition` 등)는 별명. `retrievers/filtered.py` 가 따른다(구멍 ③ 수정)
4. **자리 규약** — 도메인 값은 `facets`. `metadata`·`extra`·`detail`·`raw_meta` 는 CORE-PROVENANCE·STRUCTURE-LOCATION 전용

**원칙만 확정 · 구현은 7b (파서 트랙 뒤)**
5. 🔴 **같은 key 에 다른 값이면 조용히 덮어쓰지 않는다** (구멍 ① — 문서 facet vs 블록 facet). "블록이 이긴다" 같은 우선 규칙은 **아직 정하지 않았다** — 파서가 블록 메타데이터를 실제로 어떻게 주는지 보고 정한다
6. 🔴 **서로 다른 facet 값이 섞인 청크에서 임의의 한 값을 대표값으로 고르지 않는다** (구멍 ②). 지금의 "첫 element 값" 은 **폐기 대상**이다.
   후보: 모두 같음 → 유지 · 충돌 → 제거 + 충돌 기록 · **일부 element 에 키가 없음 → (미확정)** — 파서 메타데이터 특성을 보고 정한다

**안 넣는 것** — 타입 있는 값 · 값별 confidence·provenance · derived attribute · facets 를 임베딩 텍스트에 넣기(frozen 에 걸린다) · `edition` 정리(BORDER) · `filterable` 배선 · 코퍼스 `query_filters.yaml`

**P0-7 상태** — inventory ✅ · 7a ✅ · **7b ⏸ → P0-7 은 DONE 아니다.** TMKR C-1 의 본체(①·②)가 남아 있다

## 6. 🔴 트랙 충돌

①·② 는 `rag/schema/document.py`(ParsedBlock)·`rag/normalize/build.py`·`rag/chunkers/strategies/*` 를 고친다 — **파서 트랙(P0-4 Fusion)이 고칠 파일과 같다.**
③ 은 `rag/retrievers/filtered.py` 만 — 겹치지 않는다.
⇒ 병렬 규칙상 **③ 은 지금 해도 되고, ①·② 는 파서 트랙 계약이 선 뒤에**.

## 7. 7b 착수 조건

- 파서 트랙(P0-4 Fusion)이 `ParsedBlock`·`build_elements` 계약을 세운 뒤
- 결정할 것: ① 충돌 시 행동(선다 / 제거+기록) · ② "일부 element 에 키 없음" 의 의미 · 충돌 기록을 어디에 남기나(청크 metadata 는 CORE·STRUCTURE 전용이다 — 자리부터 정한다)
