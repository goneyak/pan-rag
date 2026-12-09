# PAN-RAG

**A contract-driven toolkit for building, evaluating and auditing retrieval-augmented generation pipelines.**

PAN-RAG separates document processing, retrieval, context construction and evaluation so that changes can be tested against explicit inputs and failures attributed to the correct layer. It is a research and engineering toolkit, not a hosted application or production-ready enterprise RAG service.

[Quickstart](#quickstart) · [Architecture](docs/architecture.md) · [Support matrix](docs/operations.md#support-matrix) · [Validation & limitations](#validation-and-limitations) · [한국어 안내](#한국어-안내)

## Verified engineering results

The completed code audit was verified on Python 3.12 and 3.13 with **1,062 passing tests** per environment (858 at the original baseline), seven historical-data skips and one expected failure. The [final main CI run](https://github.com/goneyak/pan-rag/actions/runs/48204297059) also checks an offline end-to-end retrieval example, repeatable evaluation outputs and artifact integrity.

The engineering contribution is reproducibility and explicit failure boundaries, not a claim that any retrieval model is more accurate on real documents. Start with the [offline example](examples/offline-lexical/README.md) or read the [final audit](knowledge/p15-final-audit.md).

## Engineering focus

| Problem | Design |
|---|---|
| Document structures differ | Typed elements, format-aware locators, structural lineage and table-aware chunks. |
| Retrieval comparisons can be biased | Explicit candidate population; indexed BM25 and dense retrieval share vector-backed membership. Independent lexical retrieval has its own identity. |
| Configurations silently drift | Resolved recipes, policy and prompt digests, build compatibility, explicit unsupported combinations. |
| Retrieved evidence is not necessarily delivered evidence | Context budget, exact fragment and rank tracking, grounding and citation checks against delivered fragments. |
| Results become impossible to compare | Sealed run pairs, observed input digests, cohort and scoring compatibility checks before paired statistics. |
| Sensitive inputs may leave the process | Explicit external-call governance, loopback-only Ollama transport and cached/local model lookup. These are application controls, not security certification. |

## Architecture

```mermaid
flowchart TD
    A[Source documents] --> B[Parser / imported artifact]
    B --> C[Normalize + resolve structure]
    C --> D[Chunk and preserve lineage]
    D --> E[Vector index artifact]
    D --> F[Independent lexical population]
    E --> G[Indexed dense / BM25 / hybrid / sparse]
    F --> H[Offline BM25]
    Q[Query + resolved recipe] --> I[Planner / rewrite / filters]
    I --> G
    I --> H
    G --> J[Configured retrieval postprocessing]
    H --> J
    J --> K[Retrieval evaluation]
    J --> L[Context budget + egress gate]
    L --> M[Generator]
    M --> N[Delivered-evidence checks]
    K --> O[Sealed run evidence]
    N --> O
    O --> P[Compatible paired comparison / replay]
```

The diagram shows the logical paths, not every supported combination. Independent lexical mode supports query/evaluation only; generation and learned sparse are restricted by runner. See the [architecture](docs/architecture.md) and [operations guide](docs/operations.md) for exact boundaries.

## Quickstart

Prerequisites: Python 3.12 or 3.13 (CI-tested) and uv. First-time dependency installation requires a package index unless all necessary artifacts are cached. From the repository root:

```bash
uv sync --locked
./run.sh toy
```

The toy smoke test covers parsing through chunking, not retrieval or generation.

**Run an actual offline retrieval and evaluation example** using the [step-by-step walkthrough](examples/offline-lexical/README.md). It uses two invented Markdown documents, one deliberately missing document, a complete lexical recipe and a synthetic golden set. It needs no dense index, model server or credentials. Repeat the run at a new output path and compare the sealed results.

For the core regression suite (HTML/PDF extras included):

```bash
uv sync --locked --extra html --extra pdf
./run.sh test -q -ra
```

For an already prepared offline environment, execute the installed interpreter directly. The [CI workflow](.github/workflows/baseline.yml) is the authoritative network-isolated test procedure, including strict skip/xfail inventory and evidence publication.

## Repository map

| Path | Purpose |
|---|---|
| [rag/](rag/) | Schemas, parsing, normalization, chunking, retrieval, query pipeline, context, guards and evaluation |
| [runners/](runners/) · [run.sh](run.sh) | CLI orchestration and component wiring |
| [examples/offline-lexical/](examples/offline-lexical/) | Standalone, synthetic retrieval/evaluation walkthrough |
| [recipes/](recipes/) · [variants/](variants/) | Historical recipe and configuration examples; not universally tuned defaults |
| [corpus.example/](corpus.example/) · [corpus.toy/](corpus.toy/) | Policy templates and synthetic smoke-test documents |
| [rag/tests/](rag/tests/) · [CI](.github/workflows/baseline.yml) | Offline contracts and regressions |
| [knowledge/](knowledge/) | Design contracts and staged audit evidence |
| [RUNBOOK.md](RUNBOOK.md) | Korean corpus-development methodology |
| [PARSING.md](PARSING.md) · [FIELD-NOTES.md](FIELD-NOTES.md) | Historical design exploration and observations |
| `corpus/` · `index/` · `runs/` | Local working data, excluded from source control |

## Validation and limitations

The audit is based on offline synthetic fixtures and exact-commit GitHub Actions evidence, not a new measurement of historical corpus quality. See the [audit index](docs/audit.md) for dated test counts and known exclusions. No performance claim is made for unseen corpora.

- Local Markdown/HTML parsing is exercised; PDF profiling and rendering are not full local PDF parsing. Live Databricks parsing and generation/judge are not certified by offline tests. PPTX/DOCX/XLSX MIME recognition does not imply parser support.
- Dense search is NumPy exhaustive search, not ANN. Local index files, no tenant isolation, authentication, document ACL enforcement or concurrent service layer.
- Multi-artifact fusion remains unwired. Some registered chunkers and refiners are not exposed by the main recipe path. Arbitrary custom parsed directories/facets are supported in independent lexical query/eval only.
- Row/document matching does not establish semantic correctness. Context budgets are character-based, not model-token limits. Some multi-axis operations are intentionally restricted.
- Hashes detect drift and accidental corruption; they are not signatures or a promise of deterministic external inference. Strict comparisons require matching observed input artifacts and evaluation contracts.
- The seven historical-data skips and one deliberate fusion xfail are explicit, not counted as passes. Line hits are descriptive, not a coverage percentage.

Real corpus data, credentials, generated indexes/results and publication approval are outside this example. This repository has no declared open-source license; no permission to redistribute is implied.

## 한국어 안내

PAN-RAG는 문서 유형과 검색 구성을 바꿔가며 **어떤 층에서 실패했는지 검증하는 RAG 개발·평가 도구**다. 완성된 챗봇이 아니다.

먼저 [오프라인 예제](examples/offline-lexical/README.md)를 실행한 뒤 [실행·보안 계약](docs/operations.md)과 [RUNBOOK](RUNBOOK.md)을 읽는다. 기존 코퍼스에서 측정한 수치는 [FIELD-NOTES](FIELD-NOTES.md) 및 기존 recipe의 역사적 기록이며, 현재 평가기와 동일한 조건에서 재검증한 수치가 아니다.
