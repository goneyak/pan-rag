# P04 — Retrieval evaluator correctness (row-document-v2)

A01/A02: anchor label and all values must occur on one newline-delimited serialized row. An unsigned number does not match a negative magnitude. Span matching and four MatchMode combinations are unchanged. Source document ID is required, and edition must match when specified in gold. The CLI explicitly passes both identities and checks them in index-presence diagnostics; P05 will restrict the candidate population.

This is row-level lexical matching, not cell-coordinate or semantic entailment. No column alignment, distinct cell assignment, unit conversion or Unicode sign equivalence is claimed. Repeated headers, captions and span heuristic limitations remain. One old row-head fixture injected a label on an unrelated line; it now tests real row labels and both numeric boundaries.

Each new case result and sidecar records row-document-v2. The CLI refuses append to old/mixed/unversioned output; use a new output path. Existing comparison tools are not a comprehensive comparability gate. Cross-version scores cannot establish retrieval improvement. No historical data or recipes are overwritten.

Synthetic example: cross-row false positive at rank 1 and true match at rank 2. Expected first relevant rank=2, Recall@1=0, Recall@3=1. The old implementation would credit rank 1 by static inspection. CI must verify new results; no historical remeasurement.