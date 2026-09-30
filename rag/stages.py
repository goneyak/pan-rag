"""RUNBOOK 단계 ↔ 코드 상태를 잇는 **기계용 정의.**

🔴 **RUNBOOK 에 구현 현황을 쓰지 않기 위해 이 파일이 있다.** `CLAUDE.md` 규칙 —
*"구현 현황을 규약 문서에 넣지 않는다. 규칙은 오래 가고 현황은 바로 낡는다."*
RUNBOOK 은 **무엇을 · 왜 이 순서로 · 어떤 게이트를** 만 갖고,
*"지금 되나 · 몇 개인가 · 어디까지 통과했나"* 는 코드가 만든다 (`./run.sh parts`).

🔴 **게이트에는 두 종류가 있고 섞으면 안 된다.**
    auto    — 코드가 판정한다 (부품이 registry 에 있나)
    measure — **재봐야 안다** (표 헤더가 소실됐나). 안 쟀으면 `?` 다. **통과가 아니다**
안 잰 것을 통과로 표시하는 순간 이 도구는 거짓 안심을 준다 — 부품판 첫 판에서 두 번 겪었다.

▲ **기계가 읽는 규약** — `title` 은 `RUNBOOK.md` 의 `## <n>.` 헤딩과 대조된다
(`rag/tests/test_stages.py`). 한쪽만 고치면 테스트가 막는다.
"""
from __future__ import annotations

from typing import Any

# kinds: 이 단계를 실행하는 registry 종류. gates: 통과 조건
STAGES: list[dict[str, Any]] = [
    # 🔴 **RUNBOOK §0 게이트를 그대로 옮긴다** `[2026-09-18]`. 앞 판은 *"문서 해시"* ·
    # *"재파싱 결정성"* 둘뿐이라 **정본과 갈라져 있었다** — 민감도·반출 패턴·스냅샷 id 가
    # 빠져 있어서, 그것들을 안 하고도 `parts` 화면이 아무 말을 안 했다.
    # 도구가 정본을 반영 못 하면 **다음 사람이 그 단계를 건너뛴다.**
    {"n": "0", "title": "Source Snapshot / 거버넌스", "kinds": [], "gates": [
        {"what": "스냅샷 id 와 해시가 있다", "how": "measure",
         "cmd": "./run.sh snapshot show",
         "note": "id 는 **내용에서 파생**된다 — 손으로 못 바꾼다 (`schema/snapshot.py`)"},
        {"what": "🔴 지금 파일이 스냅샷과 같은가 — **이게 이 층의 본체다**", "how": "measure",
         "cmd": "./run.sh snapshot verify",
         "note": "만드는 것은 한 번이고 **대조는 매번**이다. 코퍼스 변화는 에러가 아니라 "
                 "**다른 해시**로 나타난다. ▲ `./run.sh embed` 가 **색인 전에 스스로 부른다** — "
                 "불일치면 exit 2 로 멈춘다(`--ignore-snapshot` 으로 뚫을 수 있다). "
                 "`parse` 에는 **일부러 안 걸었다**: 파싱은 코퍼스를 *만드는* 단계라 "
                 "거기서 막으면 새 문서를 넣는 흐름이 막힌다"},
        {"what": "🔴 런 결과에 스냅샷 id 가 실린다", "how": "measure",
         "cmd": "index/<run>-<doc>/provenance.json · runs/*.jsonl 의 source_snapshot_id",
         "note": "골든셋 판과 **같은 이유** — 골든셋이 같아도 코퍼스가 바뀌면 비교가 무효다"},
        {"what": "🔴 민감도가 **문장으로** 있다 (§9·§11 이 읽는다)", "how": "measure",
         "cmd": "./run.sh snapshot show — governance.statement",
         "note": "근거 본문은 리랭킹·생성에서 밖으로 나간다. **뒤에서 정하면 이미 나가 있다**"},
        {"what": "🔴 반출 패턴이 **이 코퍼스에 맞게** 쓰여 있다", "how": "measure",
         "cmd": "./release.sh — 반출 검사",
         "note": "비면 **조용히 통과한다**. 코퍼스마다 다시 쓴다"},
        {"what": "🔴 같은 문서를 다시 파싱하면 같은 결과가 나오나", "how": "measure",
         "cmd": "같은 문서 2회 파싱 → `corpus/vendor/` 원본 비교",
         "note": "실측 2026-09-16: ai_parse_document 는 **비결정적**이다 "
                 "(3회 282/280/280, 유형 분포도 흔들린다). ⇒ 파싱본을 재생성하지 않는다"},
    ]},
    # 🔴 **RUNBOOK §1 게이트 넷을 그대로 옮긴다** `[2026-09-18]`. 앞 판은 부품 유무 둘뿐이라
    # **축 유무·modality 분모**가 빠져 있었다 — §0 과 같은 결함이다.
    # 부품이 있어도 *"축이 있나"* 를 안 적으면 §7·§9 가 근거 없이 돌게 된다
    {"n": "1", "title": "프로파일", "kinds": ["profiler"], "gates": [
        {"what": "맡을 프로파일러가 있다", "how": "auto", "needs": ["profiler"]},
        {"what": "🔴 문서마다 Document Profile 이 **파일로** 있다", "how": "measure",
         "cmd": "./run.sh profile <파일들>  → corpus/profiles/*.profile.json",
         "note": "화면에만 있으면 다음 세션이 다시 잰다. 그때 값이 달라져도 모른다"},
        {"what": "🔴 축(facet) 유무가 **문장으로** 있다", "how": "measure",
         "cmd": "./run.sh corpus-profile --facet-note \"…\" (--facet-name X | --no-facet)",
         "note": "축이 없으면 **축 필터·축별 배분이 무의미하다**. 값이 1개인 것도 그렇다 — "
                 "숨기면 다음 사람이 이득 없는 필터를 붙이고 의아해한다. "
                 "🔴 **kit 이 추측하지 않는다** — 코퍼스가 선언한다"},
        {"what": "🔴 modality 비중에 **분모와 숫자**가 있다", "how": "measure",
         "cmd": "./run.sh corpus-profile → modality.basis · total · counts",
         "note": "쪽/element/청크/토큰 중 무엇인지 안 적으면 **배수가 틀린다** "
                 "(FIELD-NOTES §1 에 실제 사례). 계약이 `basis` 없는 비율을 거부한다"},
        {"what": "기계용 Corpus Profile 이 있다", "how": "measure",
         "cmd": "./run.sh corpus-profile → corpus/corpus-profile.json",
         "note": "Recipe 의 재사용 키가 이걸 인용한다 — **산문만으로는 기계가 대조 못 한다**"},
    ]},
    {"n": "2", "title": "파싱 Recipe", "kinds": ["parser", "section_source"], "gates": [
        {"what": "문서의 뼈대를 만들 어댑터가 있다", "how": "auto", "needs": ["section_source"],
         "note": "포맷 무관 경로(`parsed_outline`)가 파싱본의 outline 을 읽는다 (P-012)"},
        {"what": "맡을 파서가 있다", "how": "auto", "needs": ["parser"]},
        {"what": "파서가 준 것을 층 3 이 안 버린다 (bbox·confidence·description)",
         "how": "measure", "cmd": "./run.sh loss <parsed.json>"},
        {"what": "표의 구조(행·열·헤더·병합·숫자)가 직렬화에서 살아남는다", "how": "measure",
         "cmd": "./run.sh tables <parsed.json>",
         "note": "현재 `[2026-09-29 · P-069]`: 셀 숫자 손실 0/19 · caption 탈락은 따로 센다. "
                 "과거 실측 `[09-28]`: 숫자 손실 1/19 — 표10 `<br>` 접합이었고 직렬화(` / `)에서 고쳤다. "
                 "▲ 열 어긋남(파서 출력 결함) 5/19 는 파서 쪽이라 남는다 "
                 "(원문 HTML 의 rowspan 범위가 실제 행 구조와 안 맞는다)"},
        {"what": "중복 렌더링 · 텍스트 결손을 쟀다", "how": "measure",
         "cmd": "./run.sh parsing-qa …  (Structural QA 가 잰다)",
         "note": "`[09-21]` 전엔 *(아직 재는 도구가 없다)* 였다. "
                 "빈 element 비율 · 중복 비율 · 페이지/element 소실을 판정한다"},
        {"what": "🔴 **Structural QA** — 파서가 *터졌나*", "how": "measure",
         "cmd": "./run.sh parsing-qa --parsed <elements.jsonl> --policy <parsing-qa.json>",
         "note": "▲ **이 층은 의미 오류를 못 잡는다** `[09-21 실측]` — 74건을 정정한 전/후로 "
                 "`pages 5=5 · elements 90=90 · empty 0%=0% · dup 4%=4%` 라 **두 레인을 "
                 "똑같이 통과시켰다.** 그래서 충실도 층이 따로 있다"},
        {"what": "🔴 **Fidelity QA** — 파서가 *틀렸나* (근거가 원본 이미지에만 있는 문항)",
         "how": "measure",
         "cmd": "./run.sh parsing-qa --fidelity-items <items.parser.jsonl> "
                "--fidelity-status <queries.parser.jsonl>",
         "note": "🔴 **`parts` 는 *도구가 있나* 를 말하고 *이 코퍼스가 통과했나* 는 "
                 "`parsing-qa` 가 말한다** — 둘을 섞지 않는다. "
                 "회귀 인수조건: 원본 레인 `FAIL` · 정정 레인 `PASS` (실측 09-21). "
                 "▲ 합격선은 코드가 아니라 **코퍼스 정책**(`corpus/parsing-qa.json`)이 갖는다 — "
                 "`corpus-profile.json` 은 *관측된 사실*이라 정책을 두지 않는다"},
        {"what": "`parser status = ok` 와 `parsing QA = pass` 를 가른다", "how": "measure",
         "cmd": "./run.sh parsing-qa …   exit 0 PASS · 2 FAIL · 3 NOT_MEASURED",
         "note": "🔴 **`NOT_MEASURED` 를 통과로 읽지 않는다** — 충실도셋 성숙도를 확인할 수 "
                 "없으면 여기로 떨어진다. *잴 수 없었다*를 0 으로 내보내지 않는다"},
    ]},
    {"n": "3", "title": "표현(Representation)", "kinds": ["enricher", "eligibility"], "gates": [
        {"what": "element 를 검색 가능한 형태로 만드는 부품이 있다", "how": "auto",
         "needs": ["enricher"]},
        {"what": "무엇을 색인할지 가르는 부품이 있다", "how": "auto", "needs": ["eligibility"]},
        {"what": "🔴 유형별 **구조화 가능/불가를 재서** 표로 적었다", "how": "measure",
         "cmd": "(아직 재는 도구가 없다) — 유형으로 먼저 가르고 구조화 가능한 것만 구조화한다",
         "note": "항목형(막대·파이)은 계열·값으로 떨어지지만 **추세선·분포는 VLM 이 값을 지어낸다** "
                 "⇒ 그럴듯한 오답이 근거로 색인된다 (FIELD-NOTES §3). **재기 전에는 고르지 않는다**"},
        {"what": "🔴 지어낸 값이 **원문인 척** 색인되지 않는다", "how": "measure",
         "cmd": "./run.sh loss <parsed.json> — [층 4.5] 표현",
         "note": "스키마가 강제한다 — 생성 표현은 `generated_by` 와 **원본 locator** 를 "
                 "들지 않으면 만들어지지 않는다 (`schema/representation.py`). "
                 "실측 2026-09-17: 생성물 7/7 이 표시와 locator 를 든다"},
        {"what": "🔴 **검색 경로가 없는 청크가 0 이다** (규칙으로 뺀 것과 구분한다)",
         "how": "measure", "cmd": "./run.sh loss <parsed.json> — 검색 경로 없음",
         "note": "실측 2026-09-17: **0/280 통과.** 원문 없는 도표 7개가 생성 설명 표현으로 "
                 "검색 경로를 얻었다. ▲ 규칙 제외 56개(머리말·꼬리말)는 **손실이 아니다** — "
                 "합쳐 세면 리포트가 거짓 수를 낸다 (`EligibilityOutcome`)"},
    ]},
    {"n": "4", "title": "임베딩", "kinds": ["embedder"], "gates": [
        {"what": "임베딩 부품이 있다", "how": "auto", "needs": ["embedder"]},
        {"what": "후보마다 **실측** 한도·차원을 적었다 (선언값이 아니라)", "how": "measure",
         "cmd": "./run.sh check <spec> --dry-run"},
        {"what": "표현 ↔ 임베딩 **호환 범위표**가 있다", "how": "measure",
         "cmd": "(표가 없다)",
         "note": "🔴 **양방향이다** — 표를 한 덩이로 표현하면 토큰이 크고 행 단위면 작다. "
                 "표현안을 바꾸면 호환 판정이 달라진다 (RUNBOOK §0-b)"},
        {"what": "🔴 **승자를 적지 않았다** — 이 단계는 후보를 재는 자리다", "how": "measure",
         "cmd": "variants/ · recipes/ 에 단일 승자가 박혀 있지 않은지",
         "note": "여기서 고르면 §8 이후의 비교가 이미 끝난 것이 된다"},
    ]},
    {"n": "5", "title": "청킹 · 정제", "kinds": ["chunker", "refiner"], "gates": [
        {"what": "레인별 전략이 있다", "how": "auto", "needs": ["chunker"]},
        {"what": "청크 id 가 유일하다", "how": "measure", "cmd": "./run.sh loss <parsed.json>"},
        {"what": "🔴 **한도 초과 0건** — 넘치면 그 청크는 색인에 없다", "how": "measure",
         "cmd": "./run.sh embed <문서> --recipe <id> → excluded.jsonl 이 비어야 한다",
         "note": "🔴 실측 2026-09-21: **1건 초과**(표 3,272자 > 2,048). 코퍼스 최대 표가 통째로 "
                 "검색 불가였고 골든셋 문항 하나가 원리적으로 못 맞췄다. "
                 "**큰 표는 행 단위·요약 표현이 없으면 원리적으로 안 들어간다** (§3 multi-representation)"},
        {"what": "청크 길이 분포를 봤다", "how": "measure",
         "cmd": "./run.sh loss <parsed.json> · chunk_probe",
         "note": "▲ **분포만 보는 게이트다 — 품질 판정이 아니다** (RUNBOOK §5)"},
        {"what": "정제가 **오염 없이** 줄였나", "how": "measure",
         "cmd": "(아직 재는 도구가 없다)",
         "note": "줄인 양이 아니라 **무엇이 사라졌나**를 본다"},
    ]},
    {"n": "6", "title": "골든셋", "kinds": [], "gates": [
        {"what": "골든셋이 있고 봉인됐다", "how": "measure",
         "cmd": "corpus/golden/SEALED.json · ./run.sh golden-split --seal",
         "note": "🔴 **봉인 전에는 수치를 결론으로 쓰지 않는다.** `draft` 로 잰 값은 "
                 "원본 대조가 안 된 것이다 — eval 이 그 사실을 결과에 찍는다"},
        {"what": "🔴 지표별 **검출선을 숫자로** 적었다", "how": "measure",
         "cmd": "corpus/golden/targets.json 의 n_why",
         "note": "유의성과 검출력은 다른 질문이다 (P-032). 문항 수로 **무엇을 못 재는지**를 적는다"},
        {"what": "축 값 커버리지 100%", "how": "measure",
         "cmd": "./run.sh golden-audit — 축 배분",
         "note": "축이 없는 코퍼스면 §1 이 `--no-facet` 으로 선언했는지 본다. **없음도 선언이다**"},
        {"what": "gold modality ↔ 검색 lane 대조를 **기록**했다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id> — `gold modality → 검색된 lane`",
         "note": "🔴 **다른 축이다.** figure 를 OCR 해 prose lane 으로 색인해도 gold 는 figure 다"},
        {"what": "런 결과에 골든셋 **판(version)** 이 실린다", "how": "measure",
         "cmd": "runs/*.jsonl 의 golden_version",
         "note": "없으면 어느 run 끼리 비교 가능한지 알 수 없다"},
    ]},
    {"n": "7", "title": "질의 이해 · 축 추출", "kinds": [], "gates": [
        {"what": "축 어휘 대응표가 있다", "how": "measure", "cmd": "corpus/query_filters.yaml"},
        {"what": "규칙으로 문항을 재서 *확신 / 누락 / 단서없음* 건수를 적었다", "how": "measure",
         "cmd": "(아직 재는 도구가 없다)"},
        {"what": "🔴 관문이 실제로 **요구 값을 받는다** (빈 리스트가 아니다)", "how": "measure",
         "cmd": "runs/*.jsonl 의 completeness span — required 가 비어 있지 않은지",
         "note": "🔴 실측: 축 이름을 박아둬서 `required` 가 **항상 비고 관문이 조용히 건너뛰었다.** "
                 "그리고 그 사실이 *'질의가 단일 항목'* 으로 기록됐다 (P-019)"},
        {"what": "**heldout 을 안 봤다**", "how": "measure", "cmd": "corpus/golden/SEALED.json"},
    ]},
    {"n": "8", "title": "1단 검색", "kinds": ["index", "retriever"], "gates": [
        {"what": "색인 어댑터가 있다", "how": "auto", "needs": ["index"]},
        {"what": "검색 부품이 있다", "how": "auto", "needs": ["retriever"]},
        {"what": "🔴 리랭커 없이 먼저 쟀다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id>"},
        {"what": "🔴 색인과 질의가 **같은 공간**이다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id> — 호환 검사(D-023)",
         "note": "현재 `[2026-09-29]`: `wiring.build_retriever` 가 `CompatibilityGuard` 로 감싸 "
                 "첫 `search()` 전에 정확히 한 번 대조한다 — 경계 밖 호출은 AST 테스트가 막는다. "
                 "과거 실측: 임베더가 여러 파일에 하드코딩돼 다른 모델로 색인하고 다른 모델로 질의했다. "
                 "**막히지 않았다면 그럴듯한 숫자가 나오고 전부 거짓**이었다"},
        {"what": "`Hit@k`(첫 근거)와 `Recall@k`(근거 집합)를 **병기**한다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id> — Level 2"},
        {"what": "🔴 다근거 유형이 있으면 **`All@k`** 를 같이 본다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id> — 전부회수 All@k"},
        {"what": "🔴 **`k` 를 gold 근거 집합 크기 분포에서 정했다**", "how": "measure",
         "cmd": "corpus/golden/targets.json · eval --top-k",
         "note": "근거가 평균 4개면 `All@5` 는 거의 불가능하다. "
                 "**어느 코퍼스의 `k` 든 그대로 옮기지 않는다**"},
    ]},
    {"n": "9", "title": "fan-out · 필터 · 융합 · 리랭킹", "kinds": ["reranker"], "gates": [
        {"what": "리랭커가 있다", "how": "auto", "needs": ["reranker"]},
        {"what": "🔴 조립 체인이 **선언과 일치**한다", "how": "measure",
         "cmd": "assert_wiring_matches_spec() — 조립 직후 대조 · test_pipeline_order.py",
         "note": "🔴 실측: 선언은 `soft필터→dedup→분해→MMR` 인데 실행은 `soft필터→분해→MMR→dedup` "
                 "이었다. **계약 테스트 138건이 못 잡았다** — 전부 스키마·부품 단위였고 "
                 "**조립 경계를 보는 테스트가 없었다**"},
        {"what": "🔴 **한 번에 한 레버만** 바꿨다", "how": "measure",
         "cmd": "runs/*.jsonl 의 spec — 직전 런과 diff 가 한 칸인지"},
        {"what": "🔴 `candidate_k`/`fetch` 를 **명시적으로 통제**한다", "how": "measure",
         "cmd": "./run.sh eval --recipe <id> --candidate-k",
         "note": "pool 크기가 **무엇을 건질 수 있나의 상한**이다. 기본값에 맡기면 "
                 "리랭커 효과와 pool 효과가 뭉개진다"},
    ]},
    {"n": "10", "title": "컨텍스트 구성", "kinds": ["context_builder"], "gates": [
        {"what": "검색된 것과 LLM 입력이 구분돼 기록된다", "how": "measure", "cmd": "runs/*.jsonl"},
        {"what": "중복 제거 · 순서 정하기 · 압축이 배선돼 있다", "how": "measure",
         "cmd": "runners/wiring.py",
         "note": "dedup 은 `PipelineSpec.dedup`(기본 exact) 로 `DedupedRetriever` 가 배선된다 `[정정 2026-09-29]` — "
                 "앞 판 note '배선이 꺼져 있다' 는 낡은 것이었다. 압축은 없다"},
        {"what": "컨텍스트 예산의 단위를 정했다", "how": "measure",
         "cmd": "recipe `max_context_chars`",
         "note": "현재 `[P-071]`: **글자 수 12,000 유지** — 토큰 추정은 관측용. "
                 "토큰 기준으로 바꾸는 것은 생성 모델·토크나이저가 고정되고 LLM 생성 검증이 가능해질 때다"},
    ]},
    {"n": "11", "title": "생성 · 인용 · 평가", "kinds": ["generator", "evaluator"], "gates": [
        {"what": "생성 부품이 있다", "how": "auto", "needs": ["generator"]},
        {"what": "평가 부품이 있다", "how": "auto", "needs": ["evaluator"]},
        # 🔴 **부품 유무가 아니라 "런에 기록됐나" 를 잰다.** 관문 코드가 있어도 진입점이
        # `governance` 를 안 넘기면 안 걸린다 — 그건 "있다" 가 아니다 (`test_runner_egress_wiring`)
        {"what": "🔴 근거 본문이 외부로 나가는 것을 막는 관문이 **런에 찍힌다**",
         "how": "measure",
         "cmd": "runs/*.jsonl 의 spans 에서 name=egress — verdict 와 허용 근거(decided_by·statement)"},
        {"what": "🔴 선언이 없으면 생성이 **선다** (모르면 통과가 아니라 차단)",
         "how": "measure",
         "cmd": "governance 없이 answer 를 돌려본다 → generate 가 skipped_by=egress 로 남아야 한다"},
        {"what": "🔴 **관문은 답 정확도 지표가 아니다** — 따로 센다", "how": "measure",
         "cmd": "./run.sh guard --answers runs/*.answer.jsonl",
         "note": "거른 것과 **틀린 답**을 대조해야 이 관문이 쓸모 있는지 알 수 있다. "
                 "관문 통과율을 정확도로 읽으면 거짓 안심이다"},
        {"what": "인용 **정밀도**를 따로 잰다", "how": "measure",
         "cmd": "./run.sh guard — citation",
         "note": "`grounding` 의 인용 검사는 집합 교집합이라 느슨하다. "
                 "`[n]` 이 책임지는 구간을 **그 근거에서만** 찾는 것은 다른 검사다"},
        {"what": "judge **정확도**가 있다 (사람 판정과 대조)", "how": "measure",
         "cmd": "./run.sh judge · ascore",
         "note": "🔴 judge 를 검증 없이 쓰면 **채점기의 편향이 결론이 된다**"},
    ]},
    {"n": "12", "title": "Heldout Final", "kinds": [], "gates": [
        {"what": "구성이 **freeze** 됐다", "how": "measure", "cmd": "recipes/ · variants/"},
        {"what": "freeze 후 **딱 한 번** 돌렸다", "how": "measure", "cmd": "runs/heldout*"},
        {"what": "해제 사유가 기록됐다 (풀었다면)", "how": "measure",
         "cmd": "eval --unlock-reason 이 런에 남았는지"},
        {"what": "🔴 **일반화 갭을 숫자와 기전으로 같이** 적었다", "how": "measure",
         "cmd": "(dev 대비 heldout 차이 + 왜 그런지)",
         "note": "숫자만 적으면 다음 사람이 원인을 다시 찾는다"},
    ]},
    {"n": "13", "title": "Recipe 등록", "kinds": [], "gates": [
        {"what": "Recipe 에 한계가 같이 적혀 있다", "how": "measure", "cmd": "./run.sh recipes"},
        {"what": "정본 대조 어긋남 0", "how": "measure", "cmd": "./run.sh check <spec>"},
        {"what": "`limits` 가 **최신 진단과 일치**한다", "how": "measure", "cmd": "./run.sh recipes"},
        {"what": "🔴 **가정이 새 코퍼스에서 성립하는지 확인**했다", "how": "measure",
         "cmd": "새 코퍼스에 Recipe 를 붓고 §0~§2 를 다시 돈다",
         "note": "🔴 실측 2026-09: kit 도구 **다섯 곳**이 앞 코퍼스를 암묵적으로 전제하고 있었다 "
                 "(PDF 텍스트층 · 다문서 · PDF 렌더 · 파일명 규약 · 문서 id 형식). "
                 "**Recipe 를 옮기는 것은 가정을 옮기는 것이다**"},
    ]},
]


def stage_titles() -> dict[str, str]:
    return {s["n"]: s["title"] for s in STAGES}


__all__ = ["STAGES", "stage_titles"]
