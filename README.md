# PAN-RAG

**A contract-driven toolkit for building, evaluating and auditing retrieval-augmented generation pipelines.**

PAN-RAG gives developers a modular workflow for building RAG pipelines, tracing retrieved evidence and comparing experiments under controlled conditions. Document processing, retrieval, context construction and evaluation are independently configurable, so failures can be located at the appropriate layer.

[Quickstart](#quickstart) · [Architecture](docs/architecture.md) · [Support matrix](docs/operations.md#support-matrix) · [Validation & limitations](#validation-and-limitations) · [한국어 안내](#한국어-안내)

## What you can build

- Normalize and chunk documents with format-aware source locators and structural lineage.
- Configure dense, lexical and hybrid retrieval paths and inspect candidate populations.
- Build bounded evidence context and trace citations to delivered fragments.
- Run reproducible retrieval evaluations, replay compatible experiments and compare sealed outputs.

Start with the [offline retrieval example](examples/offline-lexical/README.md) to see the pipeline in action.

## Capabilities and engineering results

The [December 12 verified CI run](https://github.com/goneyak/pan-rag/actions/runs/48933301277) recorded **1,063 passing tests** on each of Python 3.12 and 3.13 (858 at the original baseline), seven historical-data skips and one expected failure. A separate core-only job verifies the offline walkthrough without optional parser or model dependencies. [Current CI runs](https://github.com/goneyak/pan-rag/actions).

The regression suite exercises component contracts, end-to-end lexical retrieval and reproducible evaluation. See the [final engineering record](knowledge/p15-final-audit.md).

## Engineering focus

| Problem | Design |
|---|---|
| Document structures differ | Typed elements, format-aware locators, structural lineage and table-aware chunks. |
| Retrieval comparisons can be biased | Explicit candidate population; indexed BM25 and dense retrieval share vector-backed membership. Independent lexical retrieval has its own identity. |
| Configurations silently drift | Resolved recipes, policy and prompt digests, build compatibility, explicit unsupported combinations. |
| Retrieved evidence is not necessarily delivered evidence | Context budget, exact fragment and rank tracking, grounding and citation checks against delivered fragments. |
| Results become impossible to compare | Sealed run pairs, observed input digests, cohort and scoring compatibility checks before paired statistics. |
| Sensitive inputs may leave the process | Explicit external-call governance, loopback-only Ollama transport and cached/local model lookup.  |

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
    H --> R[Lexical retrieval postprocessing]
    J --> K[Retrieval evaluation]
    R --> K
    J --> L[Context budget + egress gate]
    L --> M[Generator]
    M --> N[Delivered-evidence checks]
    K --> O[Sealed run evidence]
    N --> O
    O --> P[Compatible paired comparison / replay]
```

The [architecture](docs/architecture.md) and [operations guide](docs/operations.md) describe supported combinations, runner configuration and component contracts.

## Quickstart

Prerequisites: Python 3.12 or 3.13, uv (CI uses 0.8.22), and a POSIX shell (Linux CI; Bash on macOS or WSL). PAN-RAG is a repository-based CLI toolkit, not a published Python package. First-time dependency installation requires a package index unless all necessary artifacts are cached. From the repository root:

```bash
uv sync --locked
.venv/bin/python runners/toy.py
```

This smoke test runs parsing through chunking.

**Run an actual offline retrieval and evaluation example** using the [step-by-step walkthrough](examples/offline-lexical/README.md). It uses two invented Markdown documents, one deliberately missing document, a complete lexical recipe and a synthetic golden set. It needs no dense index, model server or credentials. Repeat the run at a new output path and compare the sealed results.

For the core regression suite (HTML/PDF extras included):

```bash
uv sync --locked --extra html --extra pdf
.venv/bin/python -m pytest rag/tests -q -ra -o xfail_strict=true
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

PAN-RAG is a local research and engineering toolkit. Its CI uses synthetic fixtures to verify contracts, retrieval execution and reproducibility; semantic performance on real corpora and live external services requires separate evaluation.

- Supported parsing, retrieval, generation and fusion combinations are listed in the [support matrix](docs/operations.md#support-matrix). Dense retrieval uses exhaustive NumPy search; context budgets use characters.
- Local artifacts and external-call policies support controlled experiments, rather than multi-tenant serving, document ACL enforcement or security certification.
- Sealed artifacts detect drift; paired evaluation requires matching observed inputs and scoring contracts. The [audit index](docs/audit.md) records test exclusions and known limitations.

Real corpus data, credentials and generated results are kept outside this example. No open-source license is declared.

## 한국어 안내

PAN-RAG는 문서 유형과 검색 구성을 바꿔가며 **어떤 층에서 실패했는지 검증하는 RAG 개발·평가 도구**다. 

먼저 [오프라인 예제](examples/offline-lexical/README.md)를 실행한 뒤 [실행·보안 계약](docs/operations.md)과 [RUNBOOK](RUNBOOK.md)을 읽는다. 기존 코퍼스에서 측정한 수치는 [FIELD-NOTES](FIELD-NOTES.md) 및 기존 recipe의 역사적 기록이며, 현재 평가기와 동일한 조건에서 재검증한 수치가 아니다.
