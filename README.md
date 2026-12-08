# pan-rag — 범용 RAG 구축 kit

> **문서 파싱·청킹·검색·평가 구성을 recipe 로 바꿔 비교하는 로컬 RAG 개발 kit.**
> 사용자가 `RUNBOOK.md` 를 따라 **자기 코퍼스의 RAG 를 직접 세우는** 도구다 — 완성된 제품이 아니다.
> 한 코퍼스(한국어 정기발행 PDF)에서 끝까지 돌린 것을 범용화 대상으로 추려냈다.

**설계 원칙** — 구성이 어긋나면 **조용히 지나가지 않고 선다**(recipe 누락 축 · 색인↔질의 공간 · 원본 해시 · 미지원 조합). 이 원칙이 아직 안 지켜지는 자리는 아래 `알려진 한계` 표에 있다 — 🔴 는 먼저 읽는다. 모든 명령 × 구성 조합을 테스트로 덮은 것은 아니다.
**보장하지 않는 것** — 생성·LLM judge(실험 기능) · 재현 가능한 비교의 완전성(해시·모집단 범위, 한계 표) ·
인증·접근 제어·다중 사용자 운영 · 대규모 색인. 성능 수치(`recipes/`·`FIELD-NOTES.md`)는 **그 코퍼스의 과거 기록**이다.

## 무엇부터 읽나

| | |
|---|---|
| **`RUNBOOK.md`** | **여기서 시작한다.** 새 코퍼스에 세우는 순서 · 각 단계의 게이트. **규칙만 있다** |
| `FIELD-NOTES.md` | 한 코퍼스에서 실제로 무엇이 일어났나. **규칙이 왜 그런지** 궁금할 때만 |
| `PARSING.md` | 파싱 층 설계 재료 (포맷 어댑터 · 파서 계열 · Fusion) |
| `recipes/mgmt-slides-v1.json` | 채택된 Recipe. 🔴 **`limits` 를 먼저 읽는다** — 무엇을 못 넘었나가 거기 있다. 목록은 `./run.sh recipes` 가 말한다 |

## 전제조건 · 설치 `[2026-09-29]`

🔴 **설치·실행 계약은 `pyproject.toml` + `uv.lock` 이다.** `./run.sh <명령>` 은 `uv run --project .` 로 lock 대로
`.venv` 를 맞춘 뒤 돈다. Python 은 `requires-python >=3.12` 를 만족하는 **로컬 인터프리터**를 쓴다 — 3.12 든 3.13 이든
이미 있으면 uv 가 Python 을 내려받지 않는다(상한은 두지 않았다 · 3.13 실측 통과).

```bash
uv sync                          # 코어(pydantic·pyyaml·numpy) + dev(pytest)
uv sync --extra pdf              # pypdf · pypdfium2 · pillow — PDF 프로파일·북마크·쪽 렌더
uv sync --extra html             # beautifulsoup4 · lxml — HTML 파서
uv sync --extra databricks       # databricks-sdk — 라이브 ai_parse_document
uv sync --extra ml               # torch · FlagEmbedding — 리랭커·learned sparse (수 GB)
./run.sh toy                     # 첫날 확인. 명령마다 필요한 extra 는 run.sh 가 스스로 켠다
```

▲ **오프라인 계약** — *First-time installation requires access to the configured package index unless all required
packages and Python distributions are already present in the local uv cache. `uv sync --offline` only works when the
necessary artifacts are cached.* 무거운 extras(`ml`·`databricks`)는 기본 `uv sync` 에 딸려오지 않는다 — 그 명령을
돌릴 때 `run.sh` 가 켠다(그때 첫 설치가 일어난다).

▲ **파서 의존성 정책** — 코어는 파서를 모른다. 파서별 라이브러리는 extras 라 없으면 그 파서만 `./run.sh parts` 에
"이 환경에만 없다" 로 뜬다(결함이 아니다). 테스트(`./run.sh test`)는 `pdf`·`html` 을 켠다 — 없으면 그 파서가 정규
스위트 밖에 남아 회귀가 조용히 안 돈다(HTML 파서가 그랬다). `ml` 은 테스트에 안 든다.

uv 없이 이미 설치된 인터프리터로도 돌 수 있다(의존성이 없으면 해당 테스트는 skip):

```bash
PYTHONPATH=. python3 -m pytest rag/tests -q
```

## 구조

```
README.md       이 문서
RUNBOOK.md      새 코퍼스에 세우는 순서 — **규칙만**
FIELD-NOTES.md  한 코퍼스의 실측·사례 — **경위**
PARSING.md      파싱 층 설계
release.sh      🔴 **배포 게이트** — 테스트 · 반출 검사 · 산물 누수 · 미커밋

run.sh          진입점. CLI 명령을 runner 에 잇고 명령별 extras 를 고른다 (의존성 정본은 pyproject.toml + uv.lock)
rag/            범용층. 코드의 본체
runners/        실행 스크립트. ◐ 아직 첫 코퍼스에 묶인 자리가 있다
corpus.example/ 코퍼스 설정 틀 — **복사해서 쓴다**:  cp -r corpus.example corpus
corpus.toy/     장난감 코퍼스 — 계약의 구멍을 찾는 자리. **품질용이 아니다**
variants/       실행 스펙 · 스윕 · 프롬프트 예시
index/          (빈다) 색인 artifact 가 생기는 자리
runs/           (빈다) 측정 결과가 쌓이는 자리. append-only
recipes/        Recipe 저장소
```

## 돌려보기

```bash
./run.sh toy        # 🔴 **여기서 시작한다.** 장난감 코퍼스를 파싱부터 청킹까지 — 설치 확인용. 색인·검색·생성은 안 한다
./run.sh parts      # **RUNBOOK 단계별 상태** — 지금 §몇에 있나. `?` 는 안 쟀다는 뜻

# 🔴 **내 코퍼스를 세울 때는 여기부터다** (RUNBOOK §0) — 파싱보다 먼저다
./run.sh snapshot create --corpus-version <판> --sensitivity <public|internal|confidential> \
    --statement "<이 코퍼스를 어떻게 다루나 — 사람 말로>" --decided-by <누구> [--external-llm]
./run.sh snapshot verify        # 지금 파일이 스냅샷과 같은가. **대조는 매번이다**
./run.sh snapshot show          # 무엇이 못박혀 있나

./run.sh profile <파일>          # 파싱 **전에** 문서를 잰다 (RUNBOOK §1)
./run.sh loss <parsed.json>     # 파싱본이 청크까지 오며 **무엇을 잃는가**
./run.sh tables <parsed.json>   # 표 감사 — 행·열·헤더·병합·숫자가 살아남는지
./run.sh coupling               # 🔴 **결합 스캔** — 이 코퍼스·포맷에만 도는 자리
```

```bash
./run.sh test       # 테스트. 🔴 **개수를 여기 적지 않는다** — 현황은 낡고, 낡은 줄 모른다
./run.sh            # 진입점 목록
```

### 🔴 구성은 **recipe 하나**에서 온다 — 코드 기본값도 env 도 없다 `[P0-2 · 2026-09-28]`

색인·평가·생성·검색·진단은 전부 `--recipe <id>` 를 받는다. **주요 실행 설정**은 recipe(`recipes/<id>.json`)와
명시한 CLI override 로 풀린다 — 부품 내부 기본값 일부(적격성 규칙·리랭커 내부 인자)는 아직 recipe 밖이다. recipe 는 `ResolvedRecipe`(`rag/pipeline/resolved.py`)가 그것을 불변 스냅샷으로 푼다.
빠진 축은 코드 기본값으로 채우지 않고 **선다.** 준 CLI 인자만 recipe 를 덮고, 덮은 축은 산출물의
`overrides` 에 남는다.

```bash
./run.sh embed <문서> --recipe <id> [--index-run <새 접두어>]   # 색인 — provenance 에 build_hash
./run.sh eval  --recipe <id> --golden <골든셋> --min-status <성숙도>
./run.sh answer --recipe <id> ...                             # recipe 에 generation 층 필요
./run.sh query "<질문>" --recipe <id>
./run.sh sweep variants/sweeps/<스윕>.yaml                    # 스윕 YAML 에 recipe: 필수
./run.sh diag  --run <eval 런> ...                            # 진단은 **그 런이 쓴 구성**을 되살린다

# 골든셋 정비 — 누가 검증했나 (provenance 의 actor). 알고리즘 축이 아니라 env 로 남는다
RAGKIT_VERIFIER=<사람> ./run.sh golden-migrate ...
```

| recipe 블록 | 무엇 |
|---|---|
| `config` | 검색·후처리·생성 예산 축 + `embed_model` · `table_chunker` · `repeat_header` |
| `chunking` | 청커 값 (`structure_threshold` · prose 토큰 · block `max_chars` · record `min_cells`) |
| `embedding` | `document_prefix` · `query_prefix` · `normalization` · `representations` |
| `index` | `metric` · `max_chars`(backend 수용 한도) — 색인 이름은 최상위 `index_run` |
| `generation` | 생성기 · 프롬프트 + **`prompt_digest`**(본문 대조) · temperature · max_tokens. 생성 러너만 요구 |

🔴 **`RAGKIT_INDEX_RUN`·`EMBED_MODEL`·`TABLE_CHUNKER`·`REPEAT_HEADER` 를 주면 선다** — 조용히
무시하지 않는다. 산출물에는 `resolved_hash`(전체) · `retrieval_hash`(생성 층 제외) ·
`build_hash`(색인 내용을 바꾸는 축) 가 남고, eval 은 색인의 `build_hash` 를 지금 recipe 와 대조한다.

🔴 **`snapshot` 을 건너뛰지 않는다.** 코퍼스가 조용히 바뀌면 **모든 run 비교가 무효**인데
그 변화는 에러로 드러나지 않는다. `./run.sh embed` 가 **색인 전에 스스로 대조**하고,
어긋나면 멈춘다 — 스냅샷이 없으면 막지 않지만 런의 `index/<run>-<문서>/provenance.json` 에 `null` 로 남아
*"안 쟀다"* 를 말한다. 민감도는 **§9·§11 이 읽는다** — 근거 본문이 밖으로 나가는 자리다.

🔴 **의존성 정본은 `pyproject.toml` + `uv.lock` 이다** (위 설치 절). 무거운 것은 extras 로 갈라놨다 —
리랭커·learned sparse 는 `uv sync --extra ml`(torch). 안 쓰는 경로가 무거워지지 않게 하려는 것이다.

## 알려진 한계 — 가이드를 따라가며 알고 있어야 할 것 `[2026-09-29]`

이 kit 은 **사용자가 RUNBOOK 을 따라 자기 RAG 를 세우는 도구**다. 완성된 제품이 아니다.
🔴 표시는 **정확성 결함** — 에러 없이 결과가 틀릴 수 있는 자리다. 해당 기능이 검증 완료됐다는 뜻이 아니다.
나머지는 **지원 제한**(막히거나 안 된다고 말한다)과 **미검증 경로**다.
`(리뷰 지적 · 미대조)` 는 외부 리뷰가 짚었고 코드로 아직 확인하지 않은 것이다.

| 자리 | 무엇이 다른가 | 어떻게 쓰나 |
|---|---|---|
| 평가기 · row-document-v2 | anchor는 직렬화된 동일 행에서 label·값을 대조하고 원본 문서 및 선언된 판본을 확인한다. 열 좌표·의미 검증은 아니다 | 과거 결과와 평가기 버전이 다르다. 새 출력 경로에서 평가한다. 상세: `knowledge/p04-evaluator-correctness.md` |
| 지원 제한 · learned sparse | `sparse_vec`·`hybrid_sparse` 는 **`eval` 에만** 연결됐다. `query`·`answer`·`diag`·`pipecheck` 는 시작 시점에 "지원 안 함" 으로 선다 | sparse 구성은 `eval` 로 잰다. dense·bm25·hybrid 는 전 명령에서 된다 |
| 지원 제한 · BM25 단독 | 검색 자체는 임베더 없이 돈다. 다만 CLI 는 아직 dense 색인(`embed`)을 읽고 임베더를 만든다 — 모델 서버·색인과 분리된 **오프라인 E2E 는 없다** | BM25 를 쓰려 해도 먼저 `embed` 로 색인을 만든다 |
| BM25와 dense의 검색 모집단 · indexed-candidates-v1 | 벡터 기반 CLI 비교에서 색인 메타데이터의 청크 집합으로 통일한다. BM25 IDF도 같은 집합에서 계산한다 | 과거 결과와 모집단 정책이 다를 수 있다. 독립 lexical 경로는 아직 미지원. 상세: `knowledge/p05-population-integrity.md` |
| 🔴 해시 범위 | `retrieval_hash` 에 planner 가 없고, 필터·재작성 YAML 은 **경로만** 들어간다 (리뷰 지적 · 미대조) | 필터 파일을 고쳤으면 해시가 같아도 **다른 런**이다 — 런 메모에 적는다 |
| 🔴 생성 후 검사 | 컨텍스트가 글자 예산에 잘려도 인용·완전성 검사는 잘리기 전 본문을 본다 (리뷰 지적 · 미대조) | 생성 실패를 분석할 때 모델이 **실제로 본** 컨텍스트부터 확인한다 |
| 파서 | 로컬 파서는 **Markdown · HTML** 뿐이다. PDF·이미지는 Databricks `ai_parse_document` 레인이다. PPTX·DOCX·XLSX 는 MIME 표에만 있다 | Databricks 가 없으면 PDF 는 텍스트로 바꿔 넣거나 파서 어댑터를 붙인다 (`rag/parsers/base.py`) |
| 문서 축(facets) | core(필터·축별 배분)는 facets 를 읽는다. 현재 CLI 의 `edition` 은 **적재 경로가 붙이는 값**이고, 문서 manifest 의 임의 facets 를 청크까지 전달하는 경로는 없다 (리뷰 지적 · 미대조) | 새 축을 쓰려면 적재 경로(`runners/_corpus.py`)부터 연결한다 |
| 축별 배분 | 여러 축이 있어도 **첫 번째 축만** 배분한다 | 나머지 축의 균형은 보장하지 않는다 |
| 생성 · judge (실험 기능) | **현재 배포판에서는 생성·judge 를 실호출로 재검증하지 않았다.** `FIELD-NOTES.md` 의 judge 28/38 은 앞 코퍼스의 과거 기록이다. 생성기는 Databricks endpoint 하나다 | `answer`·`judge` 는 처음 돌릴 때 소량으로 결과를 눈으로 본다 |
| 컨텍스트 예산 | **글자 수**(`max_context_chars`)다. 토큰이 아니다 (P-071) | 모델 한도에 가까우면 여유를 둔다 |
| 연결 안 된 부품 | `DescriptionEnricher`(그림 설명 표현) · `recursive`·`whole` 청커 · overlap/병합 정제기는 있지만 `embed` 주 경로에서 recipe 로 고를 수 없다 | 필요하면 연결부터 한다 — 부품이 있다는 것과 쓸 수 있다는 것은 다르다 |
| 색인 저장 | 여러 파일을 차례로 쓴다 — 원자적이지 않고 **완료 표식이 없다.** 로더가 미완성 색인을 거절하지 못한다 | 실패 로그를 확인하고 **새 `index_run` 이름으로** 다시 돈다. 실패한 색인은 검색에 쓰지 않는다 |
| 규모 | dense 는 numpy 전수 비교다 (ANN 아님) · 색인은 로컬 파일이다 | 실험·검증용 규모. 운영 서비스(인증·ACL·동시성)는 이 kit 범위 밖이다 |
| fusion | 같은 문서의 파서 결과 둘을 합치지 않는다 — 넣으면 `FusionNotWired` 로 선다 (xfail · P0-4b) | 파서 레인은 하나씩 따로 색인해 비교한다 |

## 어디서부터 손대나

✅ **`Locator` 는 층 2~4 와 구조 층까지 하나다.** 처음 풀린 것은 층 3~4 (2026-09-16) — 층 3(`NormalizedElement`)·층 4(`Chunk.Span`)의 위치는 `unit` + 정수 순번 + `ref` 로 표현된다:
✅ **층 2 도 풀렸다 (P-064 · P0-3 3c)** — 쪽 없는 포맷은 `RawUnit`(문서 그릇) 을 내고 가짜 `page_no=1` 을 만들지 않는다. 계약 정본 `knowledge/locator-contract.md`.
✅ **구조 층도 같은 `Locator` 를 쓴다 (3e)** — 구조 전용 `LocatorUnit` Enum 은 폐기했다.
✅ **좌표도 풀렸다 (3f)** — `BBox` 폐기, `Region(locator, coordinate_space, 좌표)`. 좌표 frame 은 기록된 계보에서 복원한다(`databricks.ai_parse.image_native`·`pdf_render`, 모르면 None).
▲ 골든 **작성 도구**(`golden_*`)도 PDF 쪽 기반이다 — 의도된 범위다(계약 §2.5). **"Locator 가 풀렸다" 를 kit 전체로 읽지 않는다** `[정정 2026-09-28]`

```
NormalizedElement.unit / page_no / ref      rag/schema/element.py
Span.unit / page_start / page_end / external_ref   rag/schema/chunk.py
span_of(elements)                           rag/chunkers/base.py — 위치 계산은 여기 한 곳
```

- **정수 순번이 있는 포맷**(PDF 쪽 · PPTX 슬라이드 · XLSX 시트)은 `unit` 만 다르고 나머지는 같다.
  정렬 · 인접 병합 · span 매칭이 **그대로 산다**
- **정수 순서가 없는 포맷**(HTML DOM · 대화)은 `page_no=None` + `ref` 로 간다
- 🔴 **`unit` 이 다른 청크는 비교·병합하지 않는다** — 쪽 3 과 슬라이드 3 은 같은 3 이 아니다.
  섞이면 `span_of` 와 `adjacent_merge` 가 **거부한다**(조용히 틀리지 않는다)
- `unit` 은 **자유 문자열이다.** `Literal` 로 닫으면 새 포맷마다 코어 스키마를 고쳐야 하고,
  그건 범용 kit 이라는 목적과 어긋난다. 포맷 검증은 corpus policy 의 일이다

계약은 `rag/tests/test_locator.py` 가 지킨다. **그다음은 아래 표를 위에서부터.**

## 🔴 남은 결합 — 범용화가 끝나지 않은 자리

| 무엇 | 어디 | 왜 문제인가 |
|---|---|---|
| ✅ ~~축 이름 하드코딩~~ **파이프라인은 풀렸다 (P-020)** | 남은 곳: 러너 2 · `ContextChunk.edition` | 축 이름도 **어느 필드를 볼지도 설정이 이미 선언하고 있었다**(`ResolvedFilter.axis`·`.field`) — 코드가 안 쓰고 자기가 정했을 뿐이다. `facets` 우선, 1급 필드는 별명 (P-011). 축이 둘이면 **판정하지 않는다**. ▲ **러너 쪽은 7단계** |
| ▲ ~~코퍼스 설정 기본 경로~~ **결합이 아니다 (P-022)** | `rag/pipeline/spec.py` `filter_config` | `corpus/` 는 **이 kit 의 레이아웃**(위 `구조` 절 — 코퍼스 설정·원본·골든셋은 `corpus/` 아래)이라 코드가 알아도 된다. 🔴 **진짜 문제는 따로 있다** — 기본값이 가리키는 `corpus/query_filters.yaml` 이 **없다**. `corpus.example/` 에서 복사해야 한다 `[실측 2026-09-17]` |
| ✅ ~~코퍼스 유래 기본값~~ **recipe 에 명시 (P-071 · 2026-09-29)** | `PipelineSpec` `rrf_k`·`dedup_overfetch`·`filter_overfetch`·`lane_overfetch` · `recipes/*.json` | 부품 생성자 기본값(60·2·20·20)에 숨어 있던 후보 풀 값 4개를 spec 필드로 올려 recipe 가 갖고 해시에 든다. 배선은 항상 이 값을 넘긴다 — 부품 코드 기본값이 바뀌어도 recipe 해시가 같으면 실행이 같다. `decomposed.fetch` 는 이미 `candidate_k` 로 명시돼 있었다. ▲ **값 자체는 여전히 앞 코퍼스 유래**다 — 새 코퍼스에서 다시 잰다 |
| ◐ ~~러너의 코퍼스 결합~~ **일반 적재 설정은 분리했다 (P-023·P-026·P-027)** | 남은 것: `golden_brief.py` 의 **예시 JSON** · 앞 코퍼스 전용이던 `golden-fixes` 는 **폐기·배포 제외** `[2026-09-30]` | 목록 정본 4벌 → **1벌**(`_corpus.documents()`), 기본값 7곳·색인 이름·vendor 경로 전부 해소. 판본 결합 **12건 → 1건**. ▲ 남은 1건은 사람이 읽는 템플릿 예시라 결합이 아니다 — 다만 **앞 코퍼스 도메인이 배포본 안내문에 남아 있다** `[별건]` |
| ▲ **컨텍스트 예산은 글자 수다 — 결정: 유지 (P-071 · 2026-09-29)** | `pipeline/spec.py` `max_context_chars=12000` · `ContextPackage.estimated_tokens` | **Context budget is character-based, not tokenizer-based. Token estimates (chars/1.79) are observational only.** 토크나이저 넷 다 미설치(`tiktoken`·`transformers`·`sentencepiece`·`tokenizers`)이고 생성 모델(`databricks-llama-4-maverick`) 토크나이저를 붙이면 절단 지점이 바뀌는 behavior change 인데 실제 LLM 호출 검증을 아직 못 한다. **재검토 조건 둘**: ① 생성 모델·토크나이저가 production 대상으로 고정 ② 실제 LLM 생성 검증을 돌릴 수 있음 |
| ✅ ~~Source Snapshot 층 없음~~ **섰다** `[정정 2026-09-28]` | `rag/schema/snapshot.py` · `rag/snapshot.py` · `runners/snapshot.py` | 🔴 **이 줄이 사실과 반대였다** — 스냅샷 층은 있고 `./run.sh embed` 가 색인 전에 스스로 `verify` 를 부른다(불일치면 exit 2). 같은 README 의 `snapshot` 절과 모순이었다. ▲ 남은 것은 **런 결과에 스냅샷 id 가 실리는지**를 매번 대조하는 일이다 |
| ✅ ~~근거 반출 관문 없음~~ **있다 `[정정 2026-09-29]`** | `rag/guards/egress.py` · `rag/pipeline/runner.py` | 🔴 **이 줄이 사실과 반대였다** — `check_egress` 가 생성 직전에 돌고 span `egress` 로 런에 찍힌다(governance 없으면 `skipped_by=egress`). 남은 것은 §11 게이트 "거른 것 vs 틀린 답" 대조(`./run.sh guard`) |
| ✅ ~~`Locator` 정본이 둘~~ **하나로 합쳤다 (P-064 · 3e)** | `rag/schema/locator.py` | 구조 층 `LocatorUnit` Enum·`index` 필수를 폐기하고 통합 `Locator` 를 쓴다. HTML·MD 목차가 이제 위치(`dom`·`block` ref)를 **버리지 않는다** `[실측 2026-09-28 · R4 청크·구조 매칭 동일]` |
| ✅ ~~구조 어댑터가 PDF 전용~~ **풀렸다 (P-012)** | `parsed_outline` | 원인은 포맷이 아니라 **입력 계약**이었다 — `build()` 가 원본 경로만 받아 파싱본의 `outline` 을 못 썼다. `artifact` 를 받게 하고 포맷 무관 어댑터를 붙였다. **실측: 매칭 20% → 100%, `section_path` 3종 → 11종** |
| ✅ ~~층 2 도 쪽이 필수~~ **풀렸다 (P-064 · 3c)** | `rag/schema/document.py` (`RawUnit`) · `parsers/{html,markdown}.py` | md·html 은 `page_no=1` 을 지어내던 회피를 버리고 **문서 그릇 하나**(`Locator(unit="document")`)를 낸다. element 는 블록 ref(`dom`·`block`)로 간다. ▲ 인용 표시(`p.?`)는 3d `[실측 2026-09-28 · kari html 616 element 전부 page_no=None]` |
| ▲ **`edition` 필드가 "시점" 을 전제 — 결정: 별명 유지 (P-066·09-29)** | `schema/document.py` (`EditionSource`) | 축이 시점이 아닌 코퍼스(예: 제품 모델)도 **담기긴 해서 조용히 지나간다.** 축 결합은 러너 한 줄이 아니라 **스키마 이름에도 있다** `[실측]` `edition` 은 `facets["edition"]` 의 **별명**이고 `EditionSource` 는 호환용(스키마 밖 사용 0건). 일반 축 provenance 는 **실측 전 미도입**. R4 실물은 이 칸에 문서 id 를 담는다(BORDER) |
| ✅ ~~표는 `table_html` 강제~~ **canonical 로 확정 (P-069 · P0-6 · 2026-09-29)** | `table_text.py` `serialize` · `runners/tables.py` | md 표의 HTML 번역은 toy 3표 실측 손실 0. "숫자 손실" 의 정체는 `<br>` 접합(R4 표10)과 caption 탈락(kari 4/4)이었고 둘 다 직렬화에서 고쳤다(` / ` · `[caption] …`). 감사는 셀 숫자 손실과 caption 을 따로 센다. ▲ `md_table_to_html` 의 `\|` 이스케이프·`<`·`&` 미처리는 코드 읽기로만 확인(실물 0) — 남김 |
| ◐ ~~Parsing Orchestrator 가 없다~~ **chain·fallback 은 돈다 (P0-4a · 2026-09-29)** | `runners/parse.py` `run_chain` · `--chain` `--lane` `--overwrite` | 실행 주체가 생겼다: chain 을 순서대로 걷고 실패면 다음, 첫 성공 채택, 실제로 돌린 이름을 `fallback_chain` 에 남긴다. **있는 파싱본은 덮어쓰지 않고 채택**(비결정적 파서 보호). 두 번째 레인은 `--lane` → `{doc}-{lane}.parsed.json`. ▲ **남은 것**: `ParsersSpec` YAML 의 chain 은 실행이 안 읽는다(CLI 인자로 옮겨 적는다) · `selection` 미실행. `FIELD_STATUS` 는 그래서 NOT_WIRED 유지 |
| ◐ **fusion 이 없다 — 이제 조용히는 못 지나간다 (P0-4a L3)** | `rag/normalize/build.py` `build_document` | 입구가 artifact **목록**이 됐고 둘 이상이면 `FusionNotWired` 로 선다. `build_elements` 본문은 무변경(R4 element 바이트 동일). 🔴 합치는 규칙(selection·`SourceRole` TEXT 외 값·serial 연속)은 **P0-4b** — 같은 문서의 두 레인(`m2026-07` 와 `-r2`)을 따로 색인해 비교한 근거가 생긴 뒤 정한다. eval 은 두 레인이 한 런에 들면 chunk_id 겹침으로 선다(L2) |
| ✅ ~~층 2 가 쪽 단위에 묶여 있다~~ **풀렸다 (P-064 · 3c)** | `RawUnit` · `OutlineEntry(page_no?, ref?)` · `ParsedArtifact.units()` | `RawPage` 는 PDF **호환 입력**으로만 남고 `units()` 가 `RawUnit` 으로 바꾼다. 하류는 `units()` 하나로 읽는다 |
| ✅ ~~저장소 밖 절대경로~~ **막았다 (P-027)** | `misread_audit`·`span_audit` | 러너 둘이 다른 폴더를 절대경로로 가리켰다 — **다른 기계에서 안 돌고 배포본에 남의 폴더 구조가 실린다.** 반출 검사·루트 검사 **셋 다 놓쳤다**(모집단이 좁았다). `test_no_source_points_outside_the_repo` 를 붙였다 `[실측 2026-09-17]` |
| ◐ ~~파싱본이 낡아도 모른다~~ **원본이 바뀐 것은 막는다 `[2026-09-29]`** | `corpus/parsed/` · `runners/parse.py` · 파서 계약 | ✅ 파싱본에 원본 해시(`source_content_hash`)를 저장하고, 있는 파싱본을 채택할 때 대조한다 — **다르면 exit 1**(옛 파싱본은 해시가 없어 "대조 불가" 로 채택). ▲ 파서 쪽은 알리기만 한다 (P-024) — `_corpus.parser_drift()` 가 `parser_version` 을 대조한다(막지는 않는다 — 비결정적 파서는 재생성하면 안 된다). 🔴 **못 잡는 것**: 파서 로직을 고치고 판을 안 올리면 못 잡는다. 그 규율은 사람 몫이다 |
| ✅ ~~런 결과에 골든셋 판이 없다~~ **실린다 (P-028)** | `evaluation/loader.py` · `runners/eval_run.py` | `load_golden` 이 **내용 해시**(위조 불가)를 계산하고 `<골든셋>.version` 에서 라벨을 읽는다. `RunResult` 가 싣고 **`.spec.json` 사이드카로 디스크에 남는다**. ▲ 처음엔 **메모리에만 있었다** — 게이트가 잴 자리에 값이 없었다 `[실측 2026-09-17]` |
| ✅ ~~결정 인용 약 40개가 조회 불가~~ **범례로 명시 (09-29)** | 코드·문서의 `D-015`~`D-059` | 앞 프로젝트(`rag-kit`, 종료) 번호다. **정의가 이 저장소에 없어 받는 사람이 못 찾는다.** `P-0NN`(pan-rag) 과 접두사로 갈라놨지만 **상속분은 그대로다** — 한 줄씩 읽어야 무엇을 뜻하는지 알 수 있어 일괄 치환하지 않았다 `[2026-09-17]` 34개 `D-0NN` 은 앞 프로젝트 번호이고 보관본에도 없다(실측). **복원하지 않고** `DECISIONS.md` 머리말에 *역사적 표식* 이라고 박았다 — 주석의 설명 문장이 근거다 |
| ✅ ~~호환성 관문이 호출부 책임~~ **조립 경계에서 강제한다 `[2026-09-29]`** | `runners/wiring.py` · `rag/retrievers/guard.py` `CompatibilityGuard` | `wiring.build_retriever` 가 체인 바깥을 `CompatibilityGuard` 로 감싸 **첫 `search()` 전에 `check_compatible` 을 정확히 한 번** 부른다 — 어긋나면 검색에 닿기 전에 선다. 러너 직접 호출 0 · 경계 밖 호출은 AST 테스트가 막는다. 경위: 처음엔 검색기 10종 중 어느 것도 안 불렀고, 다른 임베딩 공간으로 검색해도 **예외도 경고도 없이 점수가 멀쩡했다** `[실측 2026-09-17]` |
| ◐ ~~맥락 보강이 bbox 에만 의존~~ **좌표 없으면 읽기 순서로 붙인다 (P0-5 · 2026-09-29)** | `chunkers/enrich.py` `resolve_context` | `region` 있으면 bbox(전과 동일 — R4 청크 내용·id 불변), 없으면 같은 표면 안 `order_in_page` 거리 ≤ 1 인 캡션·주석·제목. `context_scope` 가 `bbox`/`order` 로 **무엇으로 쟀는지** 남는다(`unmeasured:no_bbox` 폐기). ▲ **두 경로가 같은 답을 내는지는 안 쟀다** — 좌표 있는 코퍼스에서 order 로도 재서 비교하는 실험이 남았다. `context_order_distance` 는 chunker cfg |
| 🔴 **generated representation 이 색인 경로에 배선되지 않았다** `[정정 2026-09-28]` | `rag/representations/` ↔ `runners/embed_run.py` | 🔴 **Known gap** — 표현 보강(`DescriptionEnricher`)·적격성(`RulesEligibility`) **부품은 있는데 생산 색인 경로가 그것을 소비하지 않는다.** 호출부는 정의·테스트·`runners/loss.py`(진단)뿐이고, `MemoryDenseIndex.plan()` 은 `len(content) > max_chars` 한 줄만 본다. ⇒ **색인 시점 적격성이 계약으로 집행되지 않는다.** ▲ 앞 판은 이 줄을 *"풀렸다 (P-015)"* 로 적고 근거로 `./run.sh loss` 의 *"검색 경로 없음 0/280"* 을 들었다 — 그 수치는 **진단기가 자기 경로에서 잰 것**이고 **색인에 무엇이 들어갔는지가 아니다.** 인용은 원본 figure 를 가리킨다는 설계는 유효하다 |
| ✅ ~~`CorpusProfile` 이 없다~~ **있다 — 이 줄이 낡았다 (09-29 실측)** | `RUNBOOK.md` §1 | 문서 단위(`DocumentProfile`)는 생겼다(P-007). **코퍼스 단위 — 포맷 비율·축 구조·modality 분포 — 는 아직 없다.** 문서가 하나뿐이라 아직 안 아프다 `rag/schema/profile.py:102` + `runners/corpus_profile.py`(modality 비율·문서 프로파일 집계). 이 표가 실물보다 늦었다 |
| ▲ **`Recipe` 가 프로파일과 안 이어진다** | `recipes/` · `rag/profilers/` | *"이 특성이면 이 구성"* 을 고를 근거가 생겼는데 **고르는 쪽이 없다.** Recipe Registry 와 연결되어야 값을 한다 **09-29: 그대로 둔다** — "이 특성이면 이 recipe" 를 자동으로 고를 실측 근거(코퍼스 2개 이상의 프로파일↔성과 쌍)가 없다 |

## Optimizer 는 왜 없나 — **안 넣은 것이고 빠뜨린 것이 아니다**

Optimizer(조합 자동 탐색)는 **점수로 이긴 조합을 고른다.** 그래서 **검출선보다 작은 차이를
확신을 갖고 고른다** — 잡음을 결정으로 바꾼다.

`[실측]` 첫 코퍼스에서 마지막 실험의 통과 수 차이가 **검출선 안**이었고, 판정은 점수가 아니라
**기전**(modality 전이)으로 했다. **Optimizer 는 그 판정을 못 한다.**

열리는 조건 — ① 검출선이 낮을 것(문항 수) ② 탐색 공간이 열려 있을 것 ③ **Pruner** ④ 싼 평가.
🔴 **③ 이 선결이다** — 조합 폭발 × 색인 비용이라 *"가능한 후보 생성"* 이 아니라
**"불가능한 후보 제거"** 가 설계 중심이다.
▲ `runners/exp_run.py`(sweep) 가 **수동판 Optimizer** 다. 차이는 *다음 조합을 누가 고르나* 뿐이고,
검출선이 높은 동안은 **사람이 고르는 쪽이 낫다.**

## 고치고 나서 — 배포본은 `./release.sh` 로 만든다

```bash
./release.sh          # 검사만
./release.sh --go     # 검사 + dist/pan-rag-<날짜>.zip
```

**경계는 git 이 갖는다.** `git archive` 는 **HEAD 의 추적 파일**을 담는다 — `.gitignore` 는 추적을 막을 뿐
**이미 추적된 파일은 빼지 않는다.** 그래서 게이트 ③ 이 `runs/`·`index/`·`corpus/` 가 추적되고 있지 않은지 따로 본다.
⇒ **새 작업 산물이 생기면 `.gitignore` 부터 추가한다.**

게이트가 보는 것 넷 — ① 테스트 ② **반출 검사** ③ 작업 산물이 추적되고 있나 ④ 미커밋.
🔴 **④ 는 `--go` 에서 실패다** `[2026-09-30]` — 테스트는 작업본에서 돌고 zip 은 HEAD 에서 만든다.
미커밋이 있으면 검사한 것과 배포되는 것이 달라지므로 **커밋한 뒤에만** zip 을 만든다.

🔴 **반출 패턴은 코퍼스마다 다시 쓴다 — 정본은 `.egress-patterns`** (틀: `corpus.example/egress-patterns.example`).
`release.sh` 안에는 패턴을 박지 않는다 — 스크립트가 자기 패턴 줄을 건너뛰어 통과했는데 zip 에는 있었던 적이 있다.
파일이 없거나 비면 게이트가 **통과시키지 않는다**.
누수는 본문이 아니라 **테스트 픽스처 · docstring · 주석 · 상수**에 숨는다 — 실제로 처음 추릴 때
13건이 거기서 나왔다. **문서 *유형*은 지우지 않는다** — Recipe 의 재사용 키다.

## 담지 않은 것

코퍼스 원문 · 골든셋 문항 · 색인 artifact · 측정 결과.
