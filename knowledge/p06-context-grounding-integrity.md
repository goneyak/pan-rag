# P06 — Delivered context and grounding integrity

Base: `aa027df50097d5834cc4d729d7fceea683e6d6f6` (P05 merged). A05/A06 in P03. No historical artifact, model, parser, prompt template or character-budget policy changed.

- ContextPackage keeps selected full candidates for conservative preflight and adds delivered body fragments copied at serialization, preserving retrieval ranks and exact truncation.
- Missing authoritative source for any selected hit blocks the generation branch even if governance allows external LLMs. The preview is never substituted. This intentionally replaces the old preview fallback characterization test.
- Grounding, segment citation and completeness use the same delivered fragments, not reconstructed full chunks or generator-reported IDs. Empty delivered evidence stays empty. Both citation guards accept explicit validated ranks. Legacy standalone guard callers without ranks retain positional behavior.
- Completeness still uses authoritative chunk metadata for axis attribution; missing from delivered context can arise from retrieval OR budget loss and must not automatically be attributed to retrieval alone.

Synthetic tests cover truncated/dropped numeric sentinels, empty budget, misleading generator metadata, missing-source generation spy, noncontiguous ranks and invalid rank lists. Existing format and budget assertions retained. CI verification pending at initial commit; exact PR/head and measured results must be recorded after Actions completes.

Limitations: numerical heuristics do not establish semantic entailment; legacy guard_run reconstruction from historical answer records is not exact delivered evidence and remains a replay/comparability follow-up (P13). Direct generator callers and other external parse/embed/rerank/judge boundaries remain P11. No external inference or historical remeasurement performed. New live guard scores may differ from old scores; do not interpret differences as model quality changes. Next: P07 after verified user merge.

## Follow-up within PR

[PR #5](https://github.com/goneyak/pan-rag/pull/5). Initial code commit `6d09728714e38062defd6465991cdc15d0d16a24`, [Actions run 48194676525](https://github.com/goneyak/pan-rag/actions/runs/48194676525), merge checkout `c78ecd3`: Python 3.12.16 and 3.13.18 each 897 passed, 7 skipped, 1 xfailed; both offline toy steps succeeded. Subsequent follow-up must be verified at its own head.

Follow-up: substitute only template slots in a single pass so a literal {query} inside a source fragment is not silently rewritten. Reject a user template that omits the context slot. Mocked HTTP payload test checks exact inserted text; no network. Clarify the completeness warning to avoid attributing missing delivered evidence exclusively to retrieval. Template text, digest, and numeric heuristics are unchanged.
