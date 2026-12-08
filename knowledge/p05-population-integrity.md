# P05 — Controlled retrieval population

Vector-backed CLI comparisons restrict Dense, BM25, learned sparse, Hybrid and wrapper chains to indexed metadata membership in artifact order. BM25 document frequencies use the same population. A separate independent lexical-only path remains P08; this patch does not prohibit a broader standalone lexical index.

The reconstructed map is retained for diagnostics. Evaluation in_index uses indexed membership and P04 identity; non-indexed holders are reported separately. Each new evaluation case and sidecar records indexed-candidates-v1 and the SHA-256 of sorted candidate IDs. Sidecar also records indexed, reconstructed and non-indexed counts. The digest identifies membership only, not content, artifact row integrity or complete requested document coverage. Those issues remain P07. Different or unknown population/evaluator cannot be appended to the same evaluation output. Historical results remain unchanged; diagnostic reruns may differ. Broader cross-run comparison gates remain P13.

Synthetic fixture has two indexed chunks and one non-indexed chunk with unique token and gold evidence. Tests assert three retrieval modes return only indexed IDs; BM25 IDF excludes non-indexed tokens; evidence presence ignores excluded chunks; invalid IDs fail closed. No external inference.
