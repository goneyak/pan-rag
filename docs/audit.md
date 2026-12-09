# Audit and evidence index

The baseline is preserved in [baseline-v0.1.0rc0.json](../knowledge/baseline-v0.1.0rc0.json). The code audit uses synthetic/offline regression tests; historical corpus and run artifacts are not in the repository.

| Phase | Focus | Evidence |
|---|---|---|
| P02 | Frozen baseline | [Record](../knowledge/p02-baseline.md) |
| P03 | Correctness inventory | [Record](../knowledge/p03-correctness-audit.md) |
| P04 | Evaluator correctness | [Record](../knowledge/p04-evaluator-correctness.md) |
| P05 | Candidate population | [Record](../knowledge/p05-population-integrity.md) |
| P06 | Delivered context and grounding | [Record](../knowledge/p06-context-grounding-integrity.md) |
| P07 | Index and recipe integrity | [Record](../knowledge/p07-index-recipe-integrity.md) |
| P08 | Offline lexical E2E | [Record](../knowledge/p08-offline-lexical-e2e.md) |
| P09 | Corpus independence | [Record](../knowledge/p09-corpus-independence.md) |
| P10 | Component wiring | [Record](../knowledge/p10-component-wiring.md) |
| P11 | Security and egress | [Record](../knowledge/p11-security-egress.md) |
| P12 | CI quality gates | [Record](../knowledge/p12-ci-test-coverage.md) |
| P13 | Reproducibility | [Record](../knowledge/p13-reproducibility.md) |
| P14 | Documentation and executable example | [Record](../knowledge/p14-documentation.md) |
| P15 | Final audit and release readiness | [Record](../knowledge/p15-final-audit.md) |

## Dated verified test baseline

On 2026-12-09 the [P13 PR CI](https://github.com/goneyak/pan-rag/actions/runs/48202289092), head `ac7df8d52d39ced4944df2b47770278a313f9795`, passed on Python 3.12.16 and 3.13.18: 1,043 passed, 7 skipped, 1 xfailed; both toy runs, tracked source integrity and CI evidence reports succeeded. This is a historical verification point, not a promise about future commits. Consult current Actions for the exact tested SHA.

The seven skips require local historical corpus/run inputs (six parsing QA, one historical recipe comparison). The strict xfail is unwired multi-artifact fusion. The CI guard rejects changes to those node IDs, unexpected passes, missing outcomes and a lower passing floor. Observed line hits are not a line/branch coverage rate.

## Interpretation

The original 858-pass baseline and frozen historical research records are unchanged. The new tests establish specific functional and failure-path contracts, not retrieval performance on real data, clinical/enterprise reliability, or authorization to publish. See the phase documents and corresponding PR comments for precise limits. See P15 for the final scoped readiness decision; public redistribution is not approved.
