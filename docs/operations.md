# Execution, support and security

[README](../README.md) · [Architecture](architecture.md) · [Audit](audit.md)

## Support matrix

Structural wiring, not live model certification. All vector-backed modes require an appropriate existing index; indexed BM25 itself does not require query embedding. Learned sparse requires FlagEmbedding and dense+sparse artifacts.

| CLI | Dense | Indexed BM25 | Dense + BM25 | Learned sparse / hybrid sparse | Reconstructed lexical |
|---|---|---|---|---|---|
| query | Yes | Yes | Yes | No | Yes |
| eval / evalr | Yes | Yes | Yes | Yes | Yes (no reranker) |
| answer | Yes | Yes | Yes | No | No |
| pipecheck | Yes | Yes | Yes | No | No |
| diag / diagr | Raw query diagnostic | Raw query diagnostic | Raw query diagnostic | No | No |
| sweep | Via eval | Via eval | Via eval | Via eval | No |

`answer` additionally requires a generation block, policy file, model service and governance. `diag` computes a dense reference, not a replay of planner/rewrite. `guard` diagnoses previously generated answers. Use `./run.sh parts` for registry/dependency availability, not as a substitute for this matrix. See [P10](../knowledge/p10-component-wiring.md).

## Set up a real corpus

1. Keep sources, policy and gold data under local, nontracked working directories. Copy appropriate templates from `corpus.example/`; review the policies for the actual data. Do not copy historical recipe performance as a quality target.
2. Use the snapshot create/verify commands in [RUNBOOK](../RUNBOOK.md); declare sensitivity and actual authorization. Profile source formats; choose a parser explicitly.
3. Validate parsing and evidence with `parsing-qa` (0 PASS, 2 FAIL, 3 NOT_MEASURED). Use one fresh index prefix per build when using vector-backed retrieval.
4. Choose a complete recipe; the [offline walkthrough](../examples/offline-lexical/README.md) is for BM25 only. Use `./run.sh <command> --help` for exact arguments and dependencies.
5. Supply an explicit golden file and a new `--out` for each evaluation/answer. Keep the sidecar with its result. Heldout retrieval evaluation requires explicit unlock reason and records it. Compare only verified matching inputs; never mix development and heldout evidence.

Installation extras: `pdf` (profiling/rendering), `html` (HTML), `databricks` (live parsing SDK), `ml` (heavy local model adapters). The shell wrapper may install dependencies as needed. For prepared offline execution use the installed Python interpreter directly and an OS network boundary.

## New run evidence and historical results

New eval and answer refuse reuse of existing output paths or orphan sidecars. Index builds refuse overwriting a target directory. Choose a new path/prefix; do not delete historical inputs to make a command pass.

```bash
./run.sh compare /path/to/new-a.jsonl /path/to/new-b.jsonl
./run.sh compare /path/to/old-a.jsonl /path/to/old-b.jsonl --legacy-descriptive
```

The strict comparison checks seals, evaluator/cohort identity, ordered chunk and vector inputs, split, maturity and scoring thresholds. Same-recipe regression additionally checks retrieval identity and baseline source; baseline save requires a new path. Different vector/chunk inputs are not supported in strict comparison. Legacy mode reports counts only, without inference. `exps --board` does not combine incompatible groups. Runtime differences are disclosed, not causally controlled.

A process failure may leave an orphan staged artifact or sidecar. Inspect it and use a new destination, rather than treating a partial write as a completed run. These are local filesystem contracts, not distributed transactions or power-loss durability.

## Egress boundary

| Path | Application policy |
|---|---|
| Local Markdown/HTML/imported JSON | Local data processing |
| Ollama embedding/reranking/probes | Numeric loopback only; no urllib proxy or redirect |
| HF/Flag models | Existing local directory or cached snapshot; sentence-transformers remote-code opt-in rejected |
| Live Databricks parser | Explicit Governance JSON via `--egress-governance PATH`; source byte digest checked; remote overwrite refused |
| Databricks generation | Governance from snapshot, pipeline and adapter gates |
| Judge | Explicit Governance JSON via `--egress-governance PATH` before request |

Governance is an operator declaration, not document-level access authorization. Example shape (intentionally denies egress):

```json
{"sensitivity":"internal","external_llm_allowed":false,"statement":"Local processing only","decided_by":"operator","decided_at":"2026-12-09"}
```

Do not change permission simply to make a call succeed. Review endpoint ownership, SDK transport, cloud ACLs/retention, local model trust, network isolation and storage permissions separately. Local services may forward requests; cached models are not a sandbox. Answers, traces and results may contain sensitive data. No live API call or DLP certification is implied by mocked transport tests. See [P11](../knowledge/p11-security-egress.md).

## Release boundary

`release.sh` is an operator-side archive/check tool, not public distribution approval. It requires an untracked, non-placeholder local egress-pattern file, a clean worktree and pinned HEAD; it checks every tracked blob and the actual archive in memory. The default creates no distribution file; --go writes an exclusive local ZIP only. See [P15](../knowledge/p15-final-audit.md). Pattern checks are incomplete by nature; review all tracked content and history independently before any sharing. Do not use `--go` without an authorized distribution review. No open-source license has been declared.
