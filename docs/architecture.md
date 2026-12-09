# Architecture and contracts

[README](../README.md) · [Operations](operations.md) · [Audit](audit.md)

## Boundaries and responsibilities

| Layer | Implemented interface | Contract |
|---|---|---|
| Source identity | `rag/snapshot.py`, `rag/schema/snapshot.py` | Source ID and byte digest; reject duplicate IDs. Snapshot verification before embedding when supplied; absence is not proof of source identity. |
| Parsing | `rag/parsers/`, `runners/parse.py` | ParsedArtifact, RawUnit, source hash; explicit parser selection/fallback. |
| Normalization and structure | `rag/normalize/`, `rag/structure/` | Typed elements and locator/region contracts; distinguish numeric page/slide from DOM/block references. |
| Chunking | `rag/chunkers/build.py`, `rag/schema/chunk.py` | Chunk ID, content, span, facets, lineage; table block/record/both and prose flow. |
| Embedding/index | `rag/embedders/`, `rag/indexes/artifact.py` | Build hash, model/space checks, dense and optional learned sparse, staged sealed artifact, validated row mapping. |
| Query processing | `rag/query/`, `rag/pipeline/spec.py` | Planner, rewrite, configured filters/decomposition and ordering. |
| Retrieval | `rag/retrievers/`, `runners/wiring.py` | Explicit population, actual component identity, configured postprocessing; fail on unsupported wiring. |
| Context and generation | `rag/context/builder.py`, `rag/pipeline/runner.py`, `rag/generators/` | Character budget, original ranks and delivered fragments; egress preflight, generation, grounding/citation/completeness checks. |
| Evaluation | `rag/evaluation/`, `runners/eval_run.py` | Golden maturity/split, evidence identity, row matching, distinguish absent evidence from retrieval miss. |
| Evidence | `rag/contract/run_evidence.py`, `runners/compare.py` | New result pair with digests, actual consumed inputs, comparable cohort and metric contract. |

## Two retrieval populations

`indexed-candidates-v1` uses only chunk IDs present in the validated vector artifact. BM25's IDF is computed over that same set. It enables comparisons among retrieval methods on a controlled population, not between arbitrary index builds.

`lexical-reconstructed-v1` reconstructs nonblank chunks from selected parsed documents and uses BM25 without vectors or a model server. Its population is intentionally separate. Custom document metadata and parsed directories are currently available only here. There is no silent fallback between the two.

## Configuration and artifact identity

`ResolvedRecipe` requires all declared configuration fields, merges explicit CLI overrides, and derives build/retrieval/resolved hashes. The build hash excludes query-only settings, while retrieval excludes generation settings. Active policy and prompt content digests are checked. These hashes identify configuration; they do not prove that the same data were consumed.

New index artifacts are staged and sealed before publication. The reader validates manifest/inventory and dense/sparse structural constraints. Unsealed legacy artifacts receive structural validation and a warning; they do not have a retrospective seal.

New eval sidecars add exact golden digest, selected case digest, scoring/split, ordered consumed chunks and vector metadata/bytes. New answer records retain delivered fragment lengths, hashes and ranks. These are integrity checks, not authentication. The [P13 record](../knowledge/p13-reproducibility.md) explains publication and replay limitations.

## Reading the code

Start with `rag/pipeline/resolved.py` and `rag/pipeline/spec.py`; then `runners/wiring.py` for actual component composition and `rag/pipeline/runner.py` for request execution. Follow `rag/evaluation/retrieval.py` for scoring and `rag/contract/run_evidence.py` for run integrity. The [locator contract](../knowledge/locator-contract.md), [attribute contract](../knowledge/attribute-contract.md), and [candidate contract](../knowledge/index-candidate-contract.md) explain schema invariants.

The older [pipeline map](../knowledge/pipeline-map.html) is design history, not the current support matrix. Component registration alone does not establish end-to-end support.
