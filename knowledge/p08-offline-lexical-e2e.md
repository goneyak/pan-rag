# P08 — Offline lexical retrieval and evaluation

Base `8d206118743d0cc511f6bf44026132a4feec6837`; A11 from P03. Previously query/eval always loaded dense artifacts and instantiated an embedder even for BM25, and wiring eagerly constructed the dense leaf.

New explicitly selected `population_policy=lexical-reconstructed-v1` (recipe top-level or query/eval `--population-policy`) reconstructs all nonblank chunks from parsed artifacts and builds BM25 in memory. It needs no vector metadata, embeddings, model server or external network. It does not apply embedding-specific eligibility/backend length restrictions. Existing recipes default to `indexed-candidates-v1`; that controlled population and its hashes stay unchanged, including indexed BM25. No implicit fallback. Both hashes and evaluation rows identify the lexical population separately; build hash unchanged. Lexical policy currently supports query/eval only, with BM25, no reranker or MMR; unsupported combinations fail. Filter/rewrite/dedup/decompose retain existing wiring.

Example (with your own local parsed artifacts and suitable recipe):
```sh
./run.sh query "search terms" --recipe YOUR_RECIPE --retriever bm25 --population-policy lexical-reconstructed-v1
./run.sh eval --recipe YOUR_RECIPE --retriever bm25 --population-policy lexical-reconstructed-v1 --golden PATH --out NEW_PATH
```
Recipe must disable reranking and MMR; no need to invoke embed. Parsed artifacts must already exist; this is not a remote parser or LLM generation path.

Synthetic E2E tests exercise the actual Markdown parser, parsed artifact loader, normalization, structure, chunking, query CLI main, BM25, evaluation CLI main, JSONL and sidecar. Tripwires reject model initialization, dense leaf creation, vector loading and network access. Missing evidence is distinguished from retrieval failure. Tests verify population identity and unsupported modes. No user/corporate data, external API, historical artifact edits, or model changes. CI pending. Lexical quality is not a benchmark claim; additional corpus independence (P09), support matrix (P10), security (P11), and append/comparability (P13) remain. Next P09 after verified merge.
