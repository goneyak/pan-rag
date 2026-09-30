#!/usr/bin/env bash
# pan-rag — 실험 진입점.
# 이 맥의 /usr/bin/python3 은 3.9.6 이라 3.10+ 문법을 못 돌린다.
#
# 🔴 **실행 계약은 `pyproject.toml` + `uv.lock` 이다** (2026-09-29). 전엔 명령 46개가 각자
# `uv run` 에 Python 핀과 `--with` 목록을 직접 달아 의존성을 그때그때 받았다 — 재현이 안 되고, 3.12 가 없는
# 환경에서는 Python 다운로드부터 시도해 오프라인에서 죽었다. 지금은 `py "<extras>" <스크립트>` 하나로 모인다:
#   · Python 은 `requires-python >=3.12` 를 만족하는 **로컬 인터프리터**를 쓴다(있으면 다운로드하지 않는다)
#   · 의존성은 lock 대로 `.venv` 에 동기화된다. 필요한 의존성·모델이 캐시에 없으면 내려받아야 한다 — 오프라인 실행은 미리 설치된 범위에 한한다
#   · extras: pdf(pypdf·pypdfium2·pillow) · html(bs4·lxml) · databricks(sdk) · ml(torch·FlagEmbedding, 수 GB). 명령이 쓰는 것만 켠다
set -euo pipefail
cd "$(dirname "$0")"

py() {
  # py "<extra,extra>" <python 인자…>  — extras 가 비면 코어(+dev 그룹)만
  local extras="$1"; shift
  local args=()
  local IFS=','
  for e in $extras; do [[ -n "$e" ]] && args+=(--extra "$e"); done
  unset IFS
  # macOS 기본 bash 3.2 + `set -u` 에서 빈 배열 확장이 unbound 로 죽는다 — 이 관용구가 둘 다에서 안전하다
  exec uv run --project . ${args[@]+"${args[@]}"} python "$@"
}

case "${1:-help}" in
  # 인자 없이 부르면 아래 usage 로 떨어진다 — 기본값으로 실전 런에 들어가지 않는다
  # 장난감 코퍼스 — 입구부터 청킹까지 한 번. **"아무 문서에나 도나" 를 재는 자리**
  toy)   shift; py "" runners/toy.py "$@" ;;
  # 파싱 — 파일을 받아 **파서를 고르고** 돌린다. 파서가 늘면 여기로 들어온다
  parse) shift; py "databricks,html,pdf" runners/parse.py "$@" ;;
  # 🔴 층 0 — **"같은 코퍼스" 를 못박는다** (RUNBOOK §0). 여기가 첫 단계다
  snapshot) shift; py "" runners/snapshot.py "$@" ;;
  # 문서 프로파일 — **파싱 전에** 이 문서가 무엇인지 잰다 (RUNBOOK §1)
  # 🔴 **파일명이 `profile.py` 면 안 된다** `[09-21 실측]` — 파이썬이 `runners/` 를
  # `sys.path[0]` 에 자동 삽입해 **표준 `profile` 을 가린다.** transformers 가 그걸 집어
  # 리랭커가 *"의존성 없음"* 으로 죽었다. CLI 이름은 그대로 두고 파일만 갈랐다
  profile) shift; py "pdf" runners/doc_profile.py "$@" ;;
  # 층 1-a — **코퍼스 전체**를 잰다 (RUNBOOK §1-a). 문서별 프로파일이 먼저다
  corpus-profile) shift; py "" runners/corpus_profile.py "$@" ;;
  # 결합 스캔 — 이 코퍼스·포맷에만 도는 자리를 전수로
  coupling) shift; py "" runners/coupling.py "$@" ;;
  # 표 감사 — 표의 **구조**가 직렬화에서 살아남는지 (RUNBOOK §2 게이트)
  tables) shift; py "" runners/tables.py "$@" ;;
  # 오독 감사 — 파서가 **글자를 바꿔 읽었나** (RUNBOOK §2 게이트)
  # 🔴 **등록 안 된 러너는 조용히 안 돈다** `[실측 2026-09-18]` — 이 둘은 §2 게이트인데
  # 진입점이 없어 아무도 돌린 적이 없었다. `misread` 는 `pypdf` 가 안 붙어 `ModuleNotFoundError`,
  # `section-match` 는 분모 0 에서 `ZeroDivisionError` 로 죽고 있었다.
  # ▲ `misread` 는 원본 PDF 를 다시 열어 대조하므로 `pypdf` 가 필요하다 —
  #   *"파싱본에 없다"* 는 주장은 **원본**으로 확인한다(RUNBOOK §2)
  misread) shift; py "pdf" runners/misread_audit.py "$@" ;;
  # 구조 부착 감사 — 문서 구조를 본문에 붙일 수 있나 (RUNBOOK §2 게이트)
  section-match) shift; py "" runners/section_match_audit.py "$@" ;;
  # 손실 리포트 — 파싱본이 청크까지 오며 **무엇을 잃는가**
  loss)  shift; py "" runners/loss.py "$@" ;;
  # 조각 파싱본을 **한 문서의 여러 쪽**으로 묶는다. 슬라이드가 장당 파일로 오는 코퍼스용
  pages-to-doc) shift; py "" runners/pages_to_doc.py "$@" ;;
  # 부품판 — **어디가 끼울 수 있고 어디가 붙어 있나.** Spec 도 무거운 의존성도 필요 없다
  parts) shift; py "" runners/parts.py "$@" ;;
  # 계약 검증 — 호출 없이 Spec 과 실물을 대조한다. 바꾼 뒤엔 이걸 먼저 돌린다
  check) shift; py "pdf" -m rag.contract.validate "$@" ;;
  # ▲ numpy 는 **테스트에만** 넣는다 — 검색 층 회귀가 그것 없이는 수집 단계에서 죽는다.
  # `pytest.importorskip` 으로 건너뛰지 않는 이유: 그러면 회귀가 **조용히 안 돈다**
  # ▲ 파서 의존성(bs4·lxml)은 **런타임 선택**이지만 테스트 환경에는 넣는다 `[09-29]` — 없으면 HTML 파서가
  # 정규 스위트 밖에 남아 회귀가 조용히 안 돈다(kari 실물 게이트 1회성으로만 확인됐던 상태)
  # P0-8b — capability planner 평가. 규칙 없이 돌리면 baseline
  planner-eval) shift; py "" runners/planner_eval_run.py "$@" ;;
  test)  shift; py "html,pdf" -m pytest rag/tests "$@" ;;
  # 색인 — 청크를 벡터로. **검색은 아직 안 한다.** 진입점이 없어 러너를 직접 부르고 있었다
  embed) shift; py "pdf" runners/embed_run.py "$@" ;;
  query) shift; py "pdf" runners/query.py "$@" ;;
  eval)  shift; py "pdf" runners/eval_run.py "$@" ;;
  # 리랭커는 torch 를 끌어온다(수 GB). **별도 진입점으로 가른다** — eval 이 무거워지지 않게
  evalr) shift; py "ml,pdf" runners/eval_run.py "$@" ;;
  # 정규화 element 를 골든셋 Factory 가 읽는 jsonl 로 내보낸다
  export-elements) shift; py "pdf" runners/export_elements.py "$@" ;;
  # ── 층 6 골든셋 — **재료 → 지시문 → 조립 → 검토 → 분할** 순서다 (RUNBOOK §6)
  # 🔴 **등록 안 된 러너는 조용히 안 돈다** `[실측 2026-09-18]` — `misread`·`section-match`
  # 와 같은 이유로 여기 10개가 전부 진입점 없이 있었다. 아무도 돌린 적이 없다는 뜻이다.
  # ▲ **의존성은 추측하지 않고 `import` 를 보고 넣었다** — 아래 여섯은 표준 라이브러리만
  #   쓴다(사본 스크립트라 프로젝트 패키지도 안 탄다). 없는 `--with` 를 붙이면
  #   받는 사람 기계에서 **이유 없이 느려지거나 설치가 막힌다**
  golden-material) shift; py "" runners/golden_material.py "$@" ;;
  golden-brief) shift; py "" runners/golden_brief.py "$@" ;;
  # ▲ pydantic 이 필요해졌다 `[09-21]` — 판정 코어를 `rag/evaluation/parser_fidelity.py`
  # 로 승격하면서 `rag.evaluation` 을 import 한다. 그 전엔 stdlib 독립 스크립트였다
  # 층 2 — **Parsing QA 게이트.** exit 0 PASS · 2 FAIL · 3 NOT_MEASURED (CI 한 줄용)
  parsing-qa) shift; py "" runners/parsing_qa_run.py "$@" ;;
  golden-build) shift; py "" runners/golden_build.py "$@" ;;
  golden-audit) shift; py "" runners/golden_audit.py "$@" ;;
  golden-critic) shift; py "" runners/golden_critic.py "$@" ;;
  golden-merge) shift; py "" runners/golden_merge.py "$@" ;;
  golden-split) shift; py "" runners/golden_split.py "$@" ;;
  # ▲ 사람이 **원본 이미지**와 대조하는 화면이라 렌더러가 필요하다 (PDF→래스터 · 이미지 처리)
  # 🔴 사람 판정 → 계약 승격. `golden-migrate` 의 source 문자열 경로를 안 탄다 (C-8·C-11)
  golden-promote) shift; py "" runners/golden_promote.py "$@" ;;
  # split 을 바꾼다(판을 올린다) — 노출된 문항은 frozen_regression, heldout 은 새 문항만 (P-070)
  golden-mark) shift; py "" runners/golden_mark.py "$@" ;;
  # gold span 실재 여부 전수 대조 (RUNBOOK §2 게이트) — 2026-09-29 까지 진입점이 없었고 파일은 SyntaxError 였다
  span-audit) shift; py "" runners/span_audit.py "$@" ;;
  golden-review) shift; py "pdf" runners/golden_review.py "$@" ;;
  # ▲ 이 둘은 사본이 아니라 **이 저장소의 계약**(`rag.schema.case`·`rag.evaluation`)을 탄다 → pydantic
  golden-migrate) shift; py "" runners/golden_migrate.py "$@" ;;
  # 🔴 **폐기 `[2026-09-30 · 리뷰 R01]`** — 앞 코퍼스의 문항 id(V08·V28…)와 정답이 코드에 박혀 있어
  # 같은 id 를 쓰는 **다른 골든셋의 정답·승인을 조용히 덮었다.** 배포본에서 뺐다(.gitattributes)
  golden-fixes)
    echo "✗ golden-fixes 는 폐기됐다 — 특정 앞 코퍼스 전용이었고 다른 골든셋의 정답·승인을 덮는다." >&2
    echo "  확정 수정은 golden-review → golden-promote 로 사람 판정을 거쳐 반영한다." >&2
    exit 2 ;;
  # 층 8 — 근거로 답을 만든다 (채점 없음). 리랭커를 쓰므로 torch 가 필요하다
  answer) shift; py "ml,pdf" runners/answer_run.py "$@" ;;
  # 생성 답을 규칙으로 채점한다 (LLM judge 전 단계)
  ascore) shift; py "pdf" runners/answer_score.py "$@" ;;
  # LLM judge — 먼저 judge 를 재고 그다음 judge 로 잰다
  judge)  shift; py "pdf" runners/judge_run.py "$@" ;;
  # 관문(요청검증·인젝션·근거일치)을 생성 결과에 돌린다
  guard)  shift; py "pdf" runners/guard_run.py "$@" ;;
  # 파이프라인 전환 회귀 검사 — 기존 배선과 같은 결과인지
  pipecheck) shift; py "ml,pdf" runners/pipe_check.py "$@" ;;
  # 기준선 회귀 검사 — 총점이 아니라 **문항 전이**를 보고 종료코드로 판정한다
  regress) shift; py "" runners/regress.py "$@" ;;
  # 층 10 — Recipe Registry. "이 문서 유형엔 이 구성" + 근거 + **한계**.
  # 🔴 `--check` 가 baseline.json 과 대조한다 — 정본을 합치는 대신 어긋남을 검사로 막는다
  recipes) shift; py "" runners/recipe_store.py "$@" ;;
  # 층 8 — Experiment Runner. 스윕 정의를 받아 색인 확인·생성 → 평가 → Store 갱신.
  # 🔴 **계획이 기본이고 실행은 --go** — 한 스윕이 한 결정이다 (실험규칙 2)
  sweep) shift; py "" runners/exp_run.py "$@" ;;
  # 층 9 — Experiment Store. 런 파일을 스캔해 색인을 만들고 조회한다.
  # 🔴 **파생 색인이다** — 정본은 `runs.*.jsonl` + 사이드카다 (PLAN §2). 의존성 없음
  exps) shift; py "" runners/exp_store.py "$@" ;;
  # 두 런을 문항 단위로 짝지어 비교한다 — 총점이 아니라 fixed/regressed 를 가른다
  compare) shift; py "" runners/compare.py "$@" ;;
  # 실패 케이스를 한 건씩 열어본다 — eval 이 답하지 못하는 "왜" 를 본다
  diag)  shift; py "pdf" runners/fail_diag.py "$@" ;;
  # 리랭커를 태운 구성을 진단한다 — torch 를 끌어온다
  diagr) shift; py "ml,pdf" runners/fail_diag.py "$@" ;;
  *)
    # 🔴 모르는 명령은 **실패**다 (리뷰 · 2026-09-30) — 전엔 도움말만 찍고 0 으로 끝나 스크립트가 못 알아챘다
    rc=0; case "${1:-}" in ""|help|-h|--help) ;; *) rc=2; echo "✗ 모르는 명령: $1 — 아래 목록을 본다" >&2 ;; esac
    cat <<'USAGE'
사용법:
  ./run.sh toy                      장난감 코퍼스를 파싱부터 청킹까지 한 번 돌린다 (코어 의존성만)
  ./run.sh parse <파일…>            파싱 — 파서를 골라 돌리고 파싱본을 남긴다
  ./run.sh profile <파일…>           문서 프로파일 — 파싱 전에 잰다 (RUNBOOK §1)
  ./run.sh coupling                 결합 스캔 — 코퍼스·포맷에 묶인 자리를 전수로
  ./run.sh tables <parsed.json>     표 감사 — 행·열·헤더·병합·숫자가 살아남는지
  ./run.sh loss <parsed.json>       손실 리포트 — 파싱본이 청크까지 오며 무엇을 잃는가
  ./run.sh parts                    부품판 — 어디가 Spec 으로 갈리고 어디가 코드를 고쳐야 하나
  ./run.sh check <spec> --dry-run   실험 계약을 실물과 대조한다. 호출 없음
  ▲ `dry`·`run`·`q` 는 **제거했다** — 호출 대상(`runners/{run,q}.py`)이 없어
     조용히 죽어 있었다 (`[리뷰 지적 2026-09-15]`)
  ./run.sh test                     계약 테스트 (스키마가 깨진 입력을 막는지)
  ./run.sh query "<질문>" --recipe <id>  검색. 질문으로 근거를 찾는다 (답변 생성 안 함)
  ./run.sh evalr        eval 과 같되 리랭커(torch) 를 쓸 수 있다
                        축 둘이 분리돼 있다: --retriever {dense,bm25,hybrid}
                        --reranker {none,bge_reranker_v2_m3,bge_m3_colbert,llm_pointwise}
  ./run.sh eval         골든셋으로 검색을 채점한다. **총점이 아니라 실패 유형 분해를 본다**
                        --recipe <id> 필수 — 구성(색인·청커·검색 축)은 recipe 가 정한다
  ./run.sh diag         실패 케이스의 top-10 과 gold 의 실제 검색순위를 연다
  ./run.sh diagr        diag 과 같되 리랭커(torch) 구성을 재현한다
  ./run.sh compare A B  두 런을 짝지어 비교한다. fixed / regressed / 실패층 전이
  ./run.sh regress      기준선과 대조해 **깨진 문항이 있으면 종료코드 1**
                        --save <런파일> 로 기준선을 고정한다
  ./run.sh recipes      층 10 — Recipe 목록. --show <id> 상세 · --check 정본 대조
                        **재사용 전에 `limits` 를 읽는다** — 무엇을 못 넘었나가 거기 있다
  ./run.sh sweep <yaml> 층 8 — 스윕을 돈다. **계획이 기본** · --go 로 실행
                        색인 이름을 구성이 정한다 → 환경변수를 손으로 맞출 일이 없다
  ./run.sh exps         층 9 — 돌린 실험 전수를 색인해 본다 (파생 색인 · 정본은 runs.*)
                        --build 다시 만든다 · --board 리더보드 · --known 구성 확정만
                        ▲ 1위가 채택본이 아닐 수 있다 — 검출선 안의 차이는 순위가 무의미하다

  생성·판정 (층 8~9)
  ./run.sh answer       근거로 답을 만든다. 채점 없음. 검색 축은 eval 과 **같은 이름**
  ./run.sh ascore       생성 답을 규칙으로 채점한다. ▲ 규칙 채점과 judge 는 서로 다른 오류를 잡는다 — judge 는 검증 표본으로 믿을 만한지 먼저 잰다
  ./run.sh judge        LLM judge. **먼저 judge 를 재고 그다음 judge 로 잰다**
  ./run.sh guard        관문(요청검증·인젝션·근거일치)을 돌린다. ▲ 답 정확도 지표가 아니다

  골든셋 (층 6) — **이 순서대로 돈다.** 문항 문장은 사람·모델이 쓴다
  ./run.sh golden-material  재료 발췌 — 어느 자리가 어떤 유형의 문항을 낳을 수 있나
  ./run.sh golden-brief     작성 지시문 — 쓰기 **직전에** 조건을 한 장으로 모은다
  ./run.sh golden-build     문항 명세 → 골든셋 조립 + 근거 실재 검증
  ./run.sh golden-audit     감사 — **집합의 성질**(배분·편중·파서 독립성)
  ./run.sh golden-critic    적대 검토 — **문항 하나하나**가 말이 되는가
  ./run.sh golden-review    사람이 **원본**과 대조하는 HTML (pypdfium2·pillow)
  ./run.sh golden-merge     판본 합치기 + 스키마 차이 노출. **동결이 아니다**
  ./run.sh golden-split     층화 분할·동결. 기본은 계획만 · --seal 로 가른다
  ./run.sh golden-migrate   코퍼스 관례 JSONL → `GoldenCase` 계약 + 압박 리포트
  ▲ `golden-migrate` 는 인자화했다 `[2026-09-21]` — 앞 판은 `corpus/dev-v3.jsonl` 을 찾는데
     바로 앞 단계 `golden-split` 은 `dev.jsonl` 을 낸다. **이름이 안 맞아 사슬이 끊겨 있었다**

  점검·내보내기
  ./run.sh pipecheck    기존 배선과 QueryPipeline 이 같은 결과를 내는지 문항별 대조
  ./run.sh export-elements  정규화 element 를 골든셋 Factory 가 읽는 jsonl 로 내보낸다

  🔴 **배선 정본은 `runners/wiring.py` 다.** 검색 축을 늘리려면 거기 하나만 고친다 —
     eval · answer · diag · pipecheck 가 전부 그 조립을 쓴다
USAGE
    exit $rc ;;
esac
