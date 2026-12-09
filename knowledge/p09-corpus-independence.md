# P09 — Corpus independence

Base `5dd156c1600847382ad7acf5b6024fc29cf98cdc`; A12 corpus-independence subset.

Confirmed gaps: query/eval discovered only project-default parsed corpus; reconstructing RawDocument discarded custom facets/doc_type; legacy numeric units assumed page; standalone guard diagnostics selected only the edition axis. P08 proved a Markdown example but did not demonstrate arbitrary non-edition filtering at the CLI.

- Query and eval now accept an explicit `--parsed-dir` in lexical mode. This is runtime input, not an algorithm override. Eval requires explicit golden and output paths for a custom corpus, and uses that corpus's parent for unlock records. Vector-backed runs retain existing paths and reject this new option. No implicit fallback or global directory mutation.
- Optional `document_metadata.json` in that directory maps artifact filename stems to `facets`, `doc_type`, and `legacy_unit`. Unknown stems, unknown fields, invalid values fail. Document identity comes from the parsed artifact, not the filename. RawUnit locators are authoritative; numeric legacy raw_pages can be assigned an explicit unit. No dates or edition fabricated for lexical chunks.
- One read of parsed artifact provides normalization and structure; original file is not required. Existing parser, chunker and evaluator algorithms retained.
- Historical guard diagnostics reuse pipeline completeness_inputs for any configured single axis, rather than assuming edition. This does not restore exact historical transmitted fragments (P13).

Example metadata:
```json
{"manual-a": {"facets": {"product": "alpha"}, "doc_type": "manual"},
 "deck-b": {"legacy_unit": "slide"}}
```
Example:
```sh
./run.sh query "product alpha" --recipe MY_RECIPE --population-policy lexical-reconstructed-v1 --parsed-dir /local/parsed
./run.sh eval --recipe MY_RECIPE --population-policy lexical-reconstructed-v1 --parsed-dir /local/parsed --golden /local/gold.jsonl --out /local/new-run.jsonl
```

Synthetic tests: HTML/DOM harbor certificates and Markdown/block ceramic records, arbitrary facet filters, document-id versus artifact-stem separation, real query and eval CLI, legacy slide location, invalid metadata/path and missing explicit evaluation paths. No corpus data, new parser/model or external service. Historical recipes/results and vector-backed reconstruction unchanged. Limitations: custom directory/metadata only for lexical mode; other CLI support and component wiring P10, no proof of general quality across all languages/modalities; mixed-unit numeric outlines and full content/metadata identity and append compatibility remain P13. CI pending; final exact-head verification in PR comment. Next P10 after user merge.
