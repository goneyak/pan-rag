# P0-8 — Query Planner inventory · 설계안

> 2026-09-28 · **inventory ✅ · 계약 합의(P-067) · P0-8a ✅ · P0-8b 준비 ✅(09-29: 평가 세트·규칙 초안 · `ResolvedRecipe.planner` 블록 · 러너 배선 · baseline 러너) · 남은 것 = 사람의 approved → 규칙 검증 → recipe 에 planner 블록 선언.**
> 코드 `rag/query/planner.py` · `rag/evaluation/planner_eval.py` · 평가 세트 **정본 `corpus/planner-eval.jsonl`**(gitignore) · 틀 `corpus.example/planner-eval.jsonl`
> 근거 로그 `log/2026-09-28-pan-rag-v14.md` 재개 3 · 실행 구성 정본 P-063(`ResolvedRecipe`) · 축 정본 P-066(`facets`)

**한 문장** — **지금 kit 에는 실행 방식이 하나뿐이다: top-k 순위 검색.** Planner 의 첫 일은 새 실행기를 만드는 게 아니라
**그 하나로 풀 수 없는 질문을 조용히 흘려보내지 않고 `UNSUPPORTED` 로 멈추는 것**이다.

---

## 1. 실행 primitive (실측)

| 분류 | primitive | 근거 |
|---|---|---|
| **AVAILABLE** | dense 전수 유사도 top-k · BM25 · learned sparse · hybrid RRF · lane 필터(exclude/soft) · 축 필터(hard/soft) · 리랭커(flag_cross·colbert·llm_pointwise) · dedup · decompose(축값 자리배분) · MMR · 규칙 rewrite | 조립 `runners/wiring.py:144-231` · 실행 `rag/pipeline/runner.py:108-262` |
| **DECLARED / PARTIAL** | `FilterResolver`/`FilterPlan`(`rag/query/filters.py`) — 질의 → 축값 **파라미터 해석**. 실행 방식을 고르지 않는다 · decompose — 같은 후보를 통에 나눌 뿐 · completeness 관문 — 생성 **뒤** 사후 판정 · 골든 `type` — **평가 라벨**(`eval_run.py:437`·`answer_run.py:169`), 실행 경로에서 읽는 곳 0 | |
| **UNSUPPORTED** | 조건 전수 scan · count/sum/group-by · 표 구조 조회(TableData — `table_html` 은 검색·생성 경로에 없다) · facet 전수 필터(축 필터는 top_k×20 **순위 후보 안**에서만 거른다) · 질의별 실행 경로 선택 | grep `group.?by|aggregat|exhaust|전수|집계|planner|query_type|classify` — 주석·감사 러너만 |

🔴 **AVAILABLE 전부가 "top-k 검색의 파라미터" 다.** 끝은 언제나 `top_k` 개 순위 목록이다(`runner.py:166` 단일 `search` 호출 · 분기 없음).

**k 셋** (`rag/pipeline/spec.py`) — `candidate_k=100` 후보 폭 · `top_k=10` 최종 검색 수 · `context_k=5` 생성 근거 수. **셋 다 top-k primitive 의 파라미터**이지 "이만큼이면 충분하다" 는 판단이 아니다.

## 2. "분류는 있는데 실행은 top-k" 모양 — 없다

질의를 유형으로 나누는 코드가 **아예 없다.** 그래서 반대 위험이 있다 — 전수·집계 질문이 들어와도 **실행 전에 잡는 장치가 없다**:
top_k=10 → context_k=5 로 그대로 가고, 사후 completeness 도 축 선언이 없으면(지금 코퍼스 `axes: []`) 건너뛴다.

## 3. 골든이 요구하는 것 (판정 기준 = 정답을 정하려면 전체 집합을 알아야 하나)

| 셋 | 분포 | top-k 부적합 | 경계 |
|---|---|---|---|
| `corpus` 12 | table-lookup 5 · multi-evidence 2 · boundary 2 · no_answer 1 · false_premise 1 · doc-hit 1 | **0** | 1 (Q16 표 안의 최댓값) |
| `corpus.econ` 40 | negation 15 · doc-hit 13 · boundary 6 · table-lookup 2 · multi-evidence 2 · comparison 2 | **0** | 3 (닫힌 목록 빠짐없이 나열) |

⇒ **지금 골든에는 전수·집계 실행이 필요한 문항이 없다.** 경계 4건도 "한 표·한 목록 안" 이라 top-k 로 그 표를 찾으면 풀린다(질의 문장 기준 판정 · 근거 수 대조 안 함).
⇒ 전수·집계 executor 를 지금 만들 **실측 근거가 없다.** 반대로 **UNSUPPORTED 판정기를 잴 시험지도 없다**(해당 문항 0).

## 4. 계약 — capability gate (P-067 · 사용자 결정 2026-09-28)

**Planner 는 "지금 kit 의 capability 로 처리 가능한가" 만 정한다. "어떻게 검색하나" 는 `ResolvedRecipe` 가 정한다.**

```
Query → CapabilityPlanner → ExecutionPlan(mode, filters?, unsupported_reason, decided_by, resolved_hash?)
  RETRIEVE    → 기존 FilterResolver → ResolvedRecipe 검색 구성 → QueryPipeline.search()   (지금과 같다)
  UNSUPPORTED → 검색·생성 안 함 · capability 이유를 trace·결과에 기록하고 멈춘다
```

| 필드 | 의미 |
|---|---|
| `mode` | `RETRIEVE` \| `UNSUPPORTED` — **둘뿐** |
| `filters` | 기존 `FilterResolver` 결과를 **보관만** 한다. planner 는 별도 필터 해석기를 갖지 않는다 |
| `unsupported_reason` | UNSUPPORTED 일 때 무엇이 없어서인가 (예: `requires_exhaustive_aggregation`) |
| `decided_by` | 어느 규칙이 골랐나 · 규칙이 없으면 `no_rules` |
| `resolved_hash` | (선택) 어느 실행 구성과 함께 쓰였나 — **참조값**. 검색 구성을 소유하지 않는다 |

- 🔴 **`retrieval` 필드를 두지 않는다** — 검색 구성을 planner 가 들고 있으면 `ResolvedRecipe` 와 정본이 둘이 된다(P-063)
- 🔴 **검색 구성별 mode(`DENSE`·`HYBRID`·`FILTERED_SEMANTIC`)를 두지 않는다** — 같은 이유. `AGGREGATE` 는 primitive 가 없어 만들지 않는다
- **자리** — `QueryPipeline.run` 의 search 앞(`rag/pipeline/runner.py:166` 직전)
- **규칙이 없으면 전부 RETRIEVE** — 지금 동작과 바이트 동일. R4 frozen 게이트 불변이 조건

## 5. 규칙과 평가

- **P0-8a** — 계약 · gate · 기록 · 규칙 로더(코퍼스 선언). **활성 규칙 0** — 검증되지 않은 휴리스틱을 넣지 않는다
- **P0-8b** — planner 평가 세트로 검증된 규칙만 활성
- **planner 평가 세트는 검색 골든과 따로 둔다** — 정답 검색이 아니라 *"이 질문을 지금 capability 로 실행해도 되나"* 를 재는 과제다
  `{"query": …, "expected_mode": "UNSUPPORTED"|"RETRIEVE", "reason": …}`
  - 음성(hard negative) = 경계 4건 — 문장은 집계·전수처럼 보이지만 **한 표·한 목록 안**이라 RETRIEVE
  - 양성 = 새로 만든다 — 정답을 정하려면 **corpus 전체 집합**이 필요한 질문(전체 X 별 건수·순위·합산·top-N)
- **오류 비용** (Positive = UNSUPPORTED) — 🔴 **FN(못 푸는 질문을 top-k 로 흘림)이 FP(풀 수 있는데 막음)보다 무겁다.** FN 은 top-k 일부로 전체 집합에 대한 답을 말하는 오류, FP 는 "지원 안 함" 불편
  - 지표는 accuracy 가 아니라 **UNSUPPORTED recall** 과 **RETRIEVE precision** 을 따로. 규칙을 넓게 쓰라는 뜻이 아니다 — 검증된 규칙만 켜고, 평가에서 FN 을 무겁게 본다
- 코어에 한국어 정규식을 박지 않는다 — 규칙은 코퍼스 선언

## 5.5 P0-8b 착수 조건

- **평가 세트 정본 = `corpus/planner-eval.jsonl`** (사용자 확정 2026-09-29). `lab/` 은 이 프로젝트가 뺀 폴더라 쓰지 않는다 — `corpus/` 가 그 자리다(CLAUDE.md).
  🔴 **검색 골든(`corpus/golden/`)과 파일을 분리한다** — 골든은 *무엇을 찾아야 하나*, 이건 *이 질문을 검색 파이프라인에 보내도 되나*. 틀은 `corpus.example/planner-eval.jsonl`. `status="approved"` 는 사람만 단다
  - 음성(hard negative) 후보 = inventory 경계 4건: `corpus` 골든 **Q16**(표 안 최댓값) · `corpus.econ` **T1-004·T1-011·T1-015**(닫힌 목록 나열)
    — 🔴 실제 문항 문장은 배포본(`corpus.example/`)에 **옮기지 않았다**(반출)
  - 양성 = 새로 쓴다 — 그 코퍼스에서 **전체 집합이 필요한** 질문
- 규칙 파일(`capability_rules:`) 을 코퍼스에 두고 **draft 로 먼저** 넣어 `draft_matches` 로 관찰 → 평가에서 UNSUPPORTED recall·RETRIEVE precision 확인 → `active`
- ✅ **구현됨(09-29)** — `ResolvedRecipe.planner: PlannerSpec(policy_id, policy, policy_digest) | None`. None 이면 **해시에서 빠진다**(옛 런 동일 · 테스트 `test_no_planner_block_keeps_hash`), 있으면 digest 대조 뒤 해시에 든다. 러너는 `wiring.build_planner(resolved)` 로만 planner 를 만든다.
- 🔴 **활성 규칙은 실행 구성이다 — `ResolvedRecipe` 에 들어간다** (사용자 결정 2026-09-28). 규칙이 하나라도 `active` 면 질의 결과를 바꾸는 알고리즘 설정이므로,
  *"코퍼스 yaml 을 planner 가 몰래 읽고 `resolved_hash` 는 그대로"* 는 금지 — P0-2 에서 없앤 **두 번째 설정 통로**가 다시 생긴다(P-063).
  최소 `planner_policy_id` · `planner_policy_digest`(규칙 파일 내용 해시)가 resolved·provenance 에 실린다. **그때 `resolved_hash` 가 바뀌는 것은 회귀가 아니라 정상이다**
- 8a 의 생성자 주입은 **활성 규칙 0 이라서만** 허용된다 — 동작이 같으니 구성이 아니다
- **지금 상태(09-29)**: ①② `corpus/planner-eval.jsonl` 초안 10건(음성 5 · 양성 5, 전부 draft) · 규칙 초안 `corpus/planner-rules.yaml`(2건 draft) · `./run.sh planner-eval` baseline = approved 0 → "잰 게 없다" · draft 관찰: 양성 5 중 4 걸림, `QP-P05`("판본별로 … 집계") 는 안 걸림 → 규칙 다듬을 재료
- **순서**: ① 경계 4건을 RETRIEVE hard negative 로 ② 전수·집계 필요 문항을 UNSUPPORTED 양성으로 새로 작성 ③ 사람이 approved ④ **규칙 0 baseline** — 양성이 있으면 UNSUPPORTED recall = 0 이 정상이고 그게 정책 효과의 기준선이다 ⑤ draft 정책 ⑥ `planner_policy_id`·`digest` 를 `ResolvedRecipe`·provenance 에 ⑦ 평가 통과 뒤에만 활성

## 6. 범위 밖

aggregation·전수 scan executor · SQL/표 엔진(TableData 는 P0-6 뒤) · 질의별 retriever 전환 · LLM 분류기 · 코어 한국어 정규식 · rewrite 강화 · completeness 관문 개편
