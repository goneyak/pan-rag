# P0-2 drift inventory — 선언 ↔ 실행 대조 `[2026-09-28]`

> P0-2 `ResolvedRecipe` 의 **입력**. 구현 전에 "무엇이 어디서 정해지나" 를 전수로 박는다.
> 조사: explorer 서브에이전트 · 🔴 표시 줄은 메인이 원문을 직접 찍어 재확인했다.

## 결론

**`ExperimentSpec` 을 읽는 러너는 0개다.** 소비처는 `rag/contract/validate.py` 뿐이고, 그 검증기도
*"실행되지 않는다"* 고 스스로 출력한다(`validate.py:309-316`). drift 는 필드 몇 개의 문제가 아니라
**선언 층과 실행 층이 따로 논다.** 실제 실행 정본은 `PipelineSpec`(`rag/pipeline/spec.py`)이다.

## 설정 출처 6개

| # | 출처 | 누가 읽나 | 비고 |
|---|---|---|---|
| ① | `ExperimentSpec` YAML (`variants/*.yaml`) | `validate.py` 만 🔴 | 실행 무관 |
| ② | `PipelineSpec` | `wiring.build_retriever` → eval_run · answer_run | **실행 정본** |
| ③ | CLI argparse 기본값 | 러너마다 따로 | answer_run 이 recipe 와 다름 |
| ④ | env `RAGKIT_EMBED_MODEL`·`INDEX_RUN`·`TABLE_CHUNKER`·`REPEAT_HEADER` | `wiring.py:158-160` · `identity.py:60-65` | 색인·청킹 축의 유일한 입구 |
| ⑤ | recipe JSON `config` | `recipe_store --check` 대조만 | **실행에 안 쓰인다** |
| ⑥ | 스윕 YAML `base/sweep` | `exp_run.expand` | 키 검증 없음 |

②를 우회하는 러너: `pipe_check`(리터럴 `:44-46`) · `query`(dense 고정 `:72`) · `toy`(파서·청커 이름 하드코딩).

## 확인된 불일치

| # | 무엇 | 한쪽 | 다른 쪽 |
|---|---|---|---|
| 🔴 1 | answer_run 기본값 vs 채택 recipe(`mgmt-slides-v1`, R4) | `answer_run.py:44-46` hybrid · `bge_reranker_v2_m3` · soft · top_k 5 | `recipes/mgmt-slides-v1.json:35-48` dense · none · off · top_k 10 / context_k 5 |
| 2 | pipe_check 도 옛 구성 | `pipe_check.py:44-46` hybrid+soft+리랭커 | recipe · `runs/baseline.json` |
| 🔴 3 | **R4 가 `INDEX_RUNS` 에 없다** | recipe 축 (bge-m3, both, on) | `index_names.py:23` → `R2MS`. `index/` 에 `R2MS-*` 없음. recipe 는 env `RAGKIT_INDEX_RUN=R4` 로 덮어 재현한다(`:179`) — C-4 와 같은 뿌리 |
| 🔴 4 | 스윕 키가 조용히 버려진다 | 스윕 YAML 의 candidate_k · soft_penalty · per_value_k · mmr · dedup · top_k · filter_config | `exp_run.py:196-213` 는 일부만 넘긴다 · `expand()`(`:59-68`) 키 검증 없음 |
| 5 | dedup 기본값 | `PipelineSpec` "exact"(`spec.py:72`) | `spec_from_args` "off"(`wiring.py:179`) — D-042 의도된 차이 |
| 6 | 상한이 두 곳 | ContextBuilder `max_context_chars` | 생성기 생성자에도 따로(`databricks_chat.py:70,136`) — 어느 쪽이 먼저 자르는지 (미확정) |

## 축별 판정

| 축 | Spec 선언 | 실행 경로 | 판정 |
|---|---|---|---|
| retriever mode | `experiment.py:220` | PipelineSpec · 러너 기본값 3종 | 불일치 |
| dense_k/sparse_k · fusion · version_policy | 있음 | 연결 없음 (hybrid 는 candidate_k 사용, fusion k=60 하드코딩) | 선언만 |
| candidate_k · soft_penalty · overfetch · BM25 k1/b | **없음** | 부품 기본값 | 선언 불가 |
| reranker | dict 자유형 | 인자 없이 `cls()` → 모델·batch·max_length 하드코딩(`flag_cross.py:44-46`) | 불일치 |
| filter / lane / dedup | **없음** (`IndexSpec.filterable` 만) | PipelineSpec + CLI | 선언 불가 |
| chunker (params·topology·section_source) | 있음 | env 2개뿐 · 값은 `normalize/build.py:69-100` 하드코딩 | 미사용 |
| refiner | 있음 | 파이프라인이 안 부른다 (`refine_probe` 만) | 미사용 |
| parser (chain·selection) | 있음 | `parse.py:47` 알파벳순 첫 `can_parse` | 미사용 (→ P0-4) |
| context budget | **없음** | PipelineSpec `context_k` 5 · `max_context_chars` 12000 | 선언 불가 |
| generation | dict 자유형 | id `databricks_chat` 하드코딩 · temperature 0.0 · max_tokens 600 · timeout 180 | 선언 불가 |
| embedding | 있음 | 질의 `wiring.py:43` · 색인 `embed_run.py:363-366` 따로 · 모델은 env | 정본 둘 · Spec 미연결 |

## 안 본 것

`judge_run`·`regress` 본문 · `rag/pipeline/runner.py` 전체 · `corpus.example/*.yaml` 로더 ·
`variants/prompts/v3.json` · `golden_*`·`loss`·`tables` 등 나머지 러너. **안 본 곳의 drift 는 "없음" 이 아니다.**

---

## 🔴 색인 artifact 는 청크를 담지 않는다 — 청커가 **검색 시점 호환 축**인 이유 `[2b 실측 2026-09-28]`

    index artifact (index/{run}-{문서}/)
    ├─ embedding_results.jsonl   chunk_id · input_hash(모델에 보낸 문자열의 해시) · 모델 정보
    ├─ embeddings.npy            벡터
    └─ provenance.json           index_run · 스냅샷 · 거버넌스 — ▲ 청커 축은 없다

    검색 시 (`eval_run.load_index`)
    recipe 의 청커 축으로 청크 **재생성** → chunk_id 조인 → **input_hash 대조** → 본문 복원

R4 artifact 에 재생성 구성을 바꿔 대 본 결과:

| 재생성 구성 | chunk_id 일치 | 본문(input_hash) 일치 |
|---|---|---|
| `both` · 헤더 on (R4 실제) | 100/100 | 100/100 |
| `both` · 헤더 off | **100/100** | **34/100** |
| `block` · 헤더 on | 28/100 | 28/100 |

⇒ **chunk_id 동일 ≠ 같은 색인 입력.** `repeat_header` 는 chunk identity 에 안 들어가지만 임베딩
입력은 바꾼다. 2b 전엔 id 검사만 있어 헤더 off 재생성을 **통과**시켰고, 그러면 on 의 벡터에
off 의 본문이 붙어 채점됐다. `rag/indexes/compat.py::check_chunk_content` 가 닫는다.

**backlog (지금 안 고침)** — chunk identity 설계 부채: 입력을 바꾸는 축이 id 에 없다.
id 에 넣을지, artifact 가 본문을 직접 담을지는 별건. 되돌릴 조건: 새 artifact 형식을 정할 때.

---

## 2e audit — 2a~2d 뒤 남은 것 `[2026-09-28 · 수정 전 전수]`

정적(explorer, runners 54개 전수 — 한 무더기는 grep 만) + 동적(env 오염 실행). 🔴 줄은 원문 재확인.

| 분류 | 러너 | 상태 |
|---|---|---|
| EXECUTION ✅ | eval_run · answer_run · pipe_check · exp_run(평가) | recipe 만. 알고리즘 env 주면 선다 (동적 확인) · runtime env 만이면 같은 해시 |
| EXECUTION 🔴 | **embed_run** | recipe 없음 · `probe(doc)`→env 청커축 · `build_embedder()`→env 모델 · 🔴 `run` 기본 `"R2"` · 🔴 `EMBED_MAX_CHARS=2048` · 🔴 prefix·input_source 리터럴 · provenance 에 구성 없음 |
| EXECUTION 🔴 | query | 🔴 `TOP_K=5` · env 모델 · `probe` env |
| DIAG 🔴 | fail_diag · guard_run | `spec_from_args`(fail_diag) · argparse 알고리즘 기본값 · `load_index()` env 경로 · 옛 코퍼스 런 파일명 기본값 |
| PROBE (구성 비교가 목적) | model_compare · strategy_probe · refine_probe · embed_gate_probe · chunk_probe · loss · toy | 실험값 하드코딩은 목적상 허용 가능 — 단 `probe()` env 경로를 탄다 |
| N/A | golden_* · 파싱층 · store · compare/regress 등 | `RAGKIT_VERIFIER`(actor)만 — 비대상 |

**스키마 결손** — `ResolvedRecipe` 에 없는 알고리즘 축: `input_source` · `document_prefix` · `query_prefix` · `metric`
(🔴 `CONFIG` 가 `wiring.py:43` · `eval_run.py:73` **두 벌**) · `EMBED_MAX_CHARS` · 청커 파라미터(`normalize/build.py` 하드코딩).

**두 번째 설정 통로** — `spec_from_args` · 인자 없는 `build_embedder()`/`load_index()`/`probe()`/`read_axes()`. 소비자 약 9개.

`ExperimentSpec` 필드 상태 표시(EXECUTABLE_NOW 등) — **없다**.

### 2e 이후 `[2026-09-28 · 닫힘 판단용]`

| 분류 | 러너 | 구성 출처 |
|---|---|---|
| EXECUTION | eval · answer · pipe_check · exp · **embed** · **query** | `--recipe` → ResolvedRecipe 만 |
| DIAGNOSTIC | **fail_diag** · **guard_run** | 진단할 런의 기록(`resolve_from_run`, 해시 대조). 기록 없는 옛 런은 `--recipe` 명시 |
| PROBE | chunk_probe · strategy · refine · embed_gate · model_compare | 청커 기준점 `--recipe` 명시 + 자기 실험값 |
| PROBE (고정값) | loss · toy | 코드 안 명시값 — env 안 읽음. recipe 미연결(▲ 남은 것) |

계약 v2 — `chunking` · `embedding` · `index` 블록 추가 · `input_source` 는 축에서 **제거**(상수) ·
`CONFIG` 리터럴 세 벌 삭제 · `spec_from_args` 삭제 · `identity` 에서 EMBED_MODEL·INDEX_RUN 삭제 ·
`build_hash`(색인 내용 축)를 provenance 에 기록하고 eval 이 대조.

**최종 증명** — env 없이 `embed --recipe mgmt-slides-v1 --index-run R4-rv2 --no-cache` →
frozen R4 와 chunk_id 순서 · input_hash · **벡터 바이트(sha256 5e3ee5bffef8)** · backend 거부 · 행 메타 전부 동일 →
`eval --index-run R4-rv2` case 12건 전 필드 동일.
