# P14 — Documentation and executable quickstart

Base `a56a98fd36cd7659c499984d37ddaaad46ad8a83`. Reconciled README against P04–P13 rather than carrying forward obsolete limitations (offline BM25, policy content identity, delivered context, facets, artifact sealing, egress and run append). English-first engineering overview plus Korean navigation; separate architecture, operations/support and audit documents. Historical FIELD-NOTES, parsing research, frozen recipe and baseline are preserved.

Added a self-contained synthetic Markdown example, complete lexical recipe and golden cases (including an absent document). A regression executes the documented parse/query/eval/compare entry points in temporary storage using the current Python interpreter; no service or model. Link checks cover local Markdown links from the new entry documents. Existing production algorithms and historical artifacts unchanged. No release, visibility or license change.

The quickstart is a functional fixture, not a performance benchmark. Existing Korean RUNBOOK remains a methodology reference with a current-contract notice and corrected run recording instructions. Older design/history documents are not current execution contracts. Final CI evidence is recorded on the PR to avoid changing the verified head.
