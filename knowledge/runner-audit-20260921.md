# Runner Audit — 2026-09-21

> **1차 pass. 아무것도 고치지 않았다.** 발견을 원인 단위로 묶는 것이 이 문서의 목적이다.
> 도구 `scratchpad/audit.py` · `refine.py` (AST 기반) · 원자료 `refined.json`

## 모집단 — 무엇을 봤고 무엇을 안 봤나

- **대상 `runners/*.py` 49개 전수.** 파싱 실패 0건 (1차에 2건 실패 → Python 3.12 로 재스캔해 해소)
- **안 본 것**: `rag/` 패키지 내부 · `run.sh` · 테스트. 러너 층만 봤다
- **안 재는 것**: 정확성·성능. 이 audit 은 **범용성을 깨는 결합**만 본다
- ▲ **이 스캔은 오늘 오전 수정 뒤 상태다.** `answer_run`·`answer_score`·`judge_run` 세 건은
  이미 고친 뒤라 결함으로 안 잡힌다. **원래는 C2 가 6곳이었다**

## 원인 다섯 — 증상 수가 아니라 원인 수가 답이다

| # | 원인 | 증상 건수 | 파일 | 심각도 |
|---|---|---:|---:|---|
| **C1** | 실행 로직이 함수가 아니라 **모듈 본문**에 있다 → import 가 곧 실행이라 재사용이 `runpy` 밖에 없다 | 105 | 10 | 🔴 HIGH |
| **C2** | 평가 **모집단을 러너가 정한다** — 골든셋 경로·`min_status` 고정 | 3 (+오늘 고친 3) | 3 | 🔴 HIGH |
| **C3** | **artifact 레이아웃을 코드가 안다** — `embeddings.npy` 등을 직접 연다 | 22 | 5 | 🔴 HIGH |
| **C4** | 구성이 **환경변수 기본값으로 조용히** 정해진다 | 11 | 6 | ▲ MED |
| **C5** | 자격증명이 **사용자 홈**에 결합 | 3 | 2 | ▲ MED |

**결함 0건 러너 27/49.**

---

## C1 — 스크립트가 라이브러리 자리에 있다

**증거가 한 점을 가리킨다.** `runpy`/`subprocess` 호출 8건 중 **7건이 같은 파일 하나**를 부른다.

| 부르는 쪽 | 대상 |
|---|---|
| `embed_gate_probe.py` | `chunk_probe.py` |
| `embed_run.py` | `chunk_probe.py` |
| `eval_run.py` | `chunk_probe.py` |
| `exp_run.py` | `runners/exp_store.py` |
| `model_compare.py` | `chunk_probe.py` |
| `query.py` | `chunk_probe.py` |
| `refine_probe.py` | `chunk_probe.py` |
| `strategy_probe.py` | `chunk_probe.py` |

`chunk_probe.py` 는 모듈 최상위에서 `print` 와 파일 I/O 를 한다. **import 하면 실행된다.**
그래서 쓰는 쪽은 전부 이렇게 우회한다.

```python
sys.argv = ["chunk_probe.py", DOC]
with redirect_stdout(io.StringIO()):          # 출력이 리포트를 덮으니 삼킨다
    ns = runpy.run_path(..., run_name="__probe__")
chunks = ns["chunks"]                         # 전역 네임스페이스에서 결과를 꺼낸다
```

🔴 **이것이 C3 의 원인이기도 하다.** 청킹이 함수가 아니라서 `embed_run` 이 청크를 **다시 만들고**,
그 과정에서 artifact 경로를 알아야 한다. 한 원인이 두 층에 걸쳐 있다.

**generic target** — `chunk_probe` 의 본문을 `chunk(doc, config) -> list[Chunk]` 로 꺼내고,
러너는 그것을 **부르는 CLI wrapper** 로 남긴다. `runpy` 7건이 함께 사라진다.

### 최상위 I/O 상위 5

| runner | 건수 | 줄 | 증거 |
|---|---:|---:|---|
| `embed_run.py` | 28 | 57 | `if _snap_file.is_file() and _docs_dir.is_dir():     ` |
| `refine_probe.py` | 13 | 30 | `with redirect_stdout(io.StringIO()):     ns = runpy.` |
| `chunk_probe.py` | 12 | 56 | `print(f'■ {DOC} · 요소 {len(els)} · 노드 {len(struct.nod` |
| `query.py` | 12 | 41 | `V = np.load(ART / 'embeddings.npy')` |
| `misread_audit.py` | 11 | 62 | `for doc_id in documents():     src = source_doc(doc_` |

## C2 — 평가 모집단을 러너가 정한다

**오늘 세 곳에서 고쳤는데 세 곳이 더 있다. 코드가 글자 그대로 같다.**

| runner | line | evidence | current behavior | generic target |
|---|---:|---|---|---|
| `fail_diag.py` | 92 | `load_golden(ROOT/"corpus"/"cases.migrated.jsonl", min_status=CaseStatus.REVIEWED)` | 앞 코퍼스 파일명 고정 + `reviewed` 미만 전량 탈락 | `--golden`·`--min-status` 인자화 (`eval_run` 과 같은 이름) |
| `guard_run.py` | 35 | `load_golden(ROOT/"corpus"/"cases.migrated.jsonl", min_status=CaseStatus.REVIEWED)` | 앞 코퍼스 파일명 고정 + `reviewed` 미만 전량 탈락 | `--golden`·`--min-status` 인자화 (`eval_run` 과 같은 이름) |
| `pipe_check.py` | 43 | `load_golden(ROOT/"corpus"/"cases.migrated.jsonl", min_status=CaseStatus.REVIEWED)` | 앞 코퍼스 파일명 고정 + `reviewed` 미만 전량 탈락 | `--golden`·`--min-status` 인자화 (`eval_run` 과 같은 이름) |

▲ `golden_migrate.py`(7건)·`golden_fixes.py`(2건)의 `CaseStatus` 참조는 **상태 기계 자신**이라 결함이 아니다.

## C3 — artifact 레이아웃을 코드가 안다

| runner | 건수 | 대표 증거 |
|---|---:|---|
| `embed_run.py` | 13 | `183:embeddings.npy` |
| `eval_run.py` | 5 | `82:excluded.jsonl` |
| `query.py` | 2 | `41:embeddings.npy` |
| `_corpus.py` | 1 | `232:embeddings.npy` |
| `exp_run.py` | 1 | `75:embedding_results.jsonl` |

**`parts` §8 의 `✗ index 0` 이 여기서 나온 것이다.** 색인을 조회하는 경계가 없으니
러너마다 `.npy` 를 직접 연다. **작업 3(`IndexBase`)이 이 다섯 곳을 한 번에 닫는다.**

## C4 — 환경변수 기본값으로 조용히 정해진다

| runner | line | evidence |
|---|---:|---|
| `chunk_probe.py` | 32 | `os.environ.get('RAGKIT_TABLE_CHUNKER', 'block')` |
| `chunk_probe.py` | 41 | `os.environ.get('RAGKIT_REPEAT_HEADER', 'on')` |
| `embed_run.py` | 72 | `os.environ.get('RAGKIT_EMBED_MODEL', 'bge-m3')` |
| `eval_run.py` | 65 | `os.environ.get('RAGKIT_INDEX_RUN', 'R2')` |
| `eval_run.py` | 232 | `os.environ.get('RAGKIT_TABLE_CHUNKER', 'block')` |
| `golden_fixes.py` | 30 | `os.environ.get('RAGKIT_VERIFIER', 'reviewer-a')` |
| `golden_migrate.py` | 54 | `os.environ.get('RAGKIT_VERIFIER', 'reviewer-a')` |
| `wiring.py` | 58 | `os.environ.get('RAGKIT_EMBED_MODEL', 'bge-m3')` |
| `wiring.py` | 155 | `os.environ.get('RAGKIT_EMBED_MODEL', 'bge-m3')` |
| `wiring.py` | 156 | `os.environ.get('RAGKIT_TABLE_CHUNKER', 'block')` |
| `wiring.py` | 157 | `os.environ.get('RAGKIT_REPEAT_HEADER', 'on')` |

🔴 **오늘 이 결함을 직접 밟았다.** `RAGKIT_INDEX_RUN` 기본값이 `'R2'` 라,
정정본 레인(R3)으로 돌리려면 환경변수를 줘야 했고 안 주면 **다른 색인을 조용히 쓴다**.
`RAGKIT_EMBED_MODEL` 기본값 `'bge-m3'` 가 **두 파일**에 있는 것도 같은 병이다 —
HANDOFF 가 *"여섯 파일에 하드코딩"* 으로 기록한 그 자리다.

## C5 — 자격증명이 사용자 홈에 결합

- `judge_run.py:85` — `.databrickscfg`
- `judge_run.py:88` — `  ✗ ~/.databrickscfg 에 [`
- `parse.py:65` — `~/.databrickscfg 프로필`

▲ **kit 으로 남기기로 했으므로(A 선택) 이건 지금 안 고친다.** deployment 프로젝트로 내린다.
여기 적는 이유는 **내렸다는 사실을 남기기 위해서**다.

---

## 결함이 아닌 것 — 판정 근거가 있다

| 후보 | 왜 아닌가 |
|---|---|
| `corpus/` 경로 결합 (12파일 18건) | **P-022 가 판정했다** — `corpus/` 는 CLAUDE.md 가 정한 이 kit 의 레이아웃이라 코드가 알아도 된다. 그중 다수는 애초에 **에러 메시지 문자열**이다 |
| 이 코퍼스의 문서 id 하드코딩 | **0건.** 1차 스캔의 6건은 전부 docstring 예시였다 |
| `ROOT = Path(__file__)...` | `rag.paths` 단일 정본 관례(P-006). 결합이 아니다 |
| `golden_migrate`·`golden_fixes` 의 `CaseStatus` | 상태 기계 자신이다 |

## 이 audit 이 못 본 것

- **의미적 결합** — 문자열·AST 로 안 잡히는 것. 예: 한 러너가 다른 러너의 **출력 형식**을 전제하는 경우
- **`rag/` 내부** — 러너만 봤다. `wiring.py` 가 걸린 걸로 보아 `rag/` 에도 있을 수 있다
- **실행 검증** — 스캔이지 실행이 아니다. *"고쳐도 안 깨진다"* 는 이 문서가 보증하지 않는다
