# P10 — Component wiring and support matrix

Base `1cc8128db921a0595c47e3c4479948f938983243`; A12 component subset. Structural wiring is distinct from dependency availability, model quality, governance authorization and live-service certification.

| Execution | Dense | Indexed BM25 | Dense+BM25 | Learned sparse / dense+sparse | Reconstructed lexical |
|---|---|---|---|---|---|
| query | wired | wired | wired | rejected | wired |
| eval | wired | wired | wired | wired, flag: + dense/sparse artifact | wired |
| answer | wired, generator required | wired, generator required | wired, generator required | rejected | rejected |
| pipe_check | wired | wired | wired | rejected | rejected |
| fail_diag | raw query + dense reference | same | same | rejected | rejected |
| exp | via eval | via eval | via eval | via eval, same prerequisites | rejected |

- Index build persists dense or dense+sparse (FlagEmbedding), not ColBERT token vectors. Normalization model_native for all; none only for sentence-transformers, whose query config now receives the declared normalization. Dense metrics cosine/dot/l2. No new backend or model. Runtime checks do not rewrite or disallow reading historical recipe definitions.
- BM25 query/answer/eval/pipe_check does not need a query embedder; indexed BM25 still needs existing vector artifacts for controlled membership. fail_diag intentionally computes dense reference and raw query ranking; it is not a replay of planner/rewrite. guard_run is historical answer diagnosis, not new retrieval. exp preflights supported settings before scheduling work.
- Hard/soft filters, lane filters, exact dedup, decomposition and MMR are composed by wiring; MMR meta requires edition metadata; lexical reconstructed mode excludes MMR/rerank. Exact chain checks now require actual hybrid children and reranker ID, rather than prefix matching. No unavailable reranker fallback even with legacy strict=False. Reranker scores must have exact cardinality and finite values.
- Generation requires a wired generator; learned sparse requires a callback and nonmissing output. pipe_check exits nonzero on differences or empty cases. No new generation or sparse routes enabled. Existing governance boundaries are not expanded; P11 audits all egress paths.

Parser support: local Markdown/HTML exercised offline; imported Databricks JSON adapter is distinct from live Databricks parsing (not exercised). PDF outline/profiling is not a local full PDF parser. Multi-artifact fusion remains unwired, no new parser/fusion added. Chunking CLI uses flow/block/record; standalone whole/recursive/refiner components are not automatic recipe stages. Registry presence alone does not imply CLI support.

Synthetic tests exercise all five actual retrieval leaves on tiny matrices and weights, mocked reranker ranking, exact identity failures, unavailable component, malformed scores and invalid execution settings. Existing order characterization fixtures now include explicit child IDs. No external inference or historical writes. CI pending; final exact-head verification in PR comment. Next P11 after user merge.
