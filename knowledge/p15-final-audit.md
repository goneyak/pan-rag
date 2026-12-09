# P15 — Final audit and release readiness

Audited P14 merged commit `f3751e5fe03f94859448f7017331da12bf3b99da`, tree `da8578e7033a6ee97f718224739a16f461b30126`. The [P14 merged main CI](https://github.com/goneyak/pan-rag/actions/runs/48203525070) succeeded on both versions. P15 changes are limited to local release checking, synthetic regression tests and this report. Final exact-head and post-merge CI evidence belongs in the PR comment; no tag/version/visibility/license change is authorized here.

## Resolution of the original findings

| P03 finding | Disposition | Evidence |
|---|---|---|
| A01–A02 | Addressed: row/document identity checks | P04 |
| A03–A04 | Addressed: actual indexed candidate population and absent-evidence accounting | P05 |
| A05–A06 | Addressed: authoritative delivered context, missing-context denial, adapter egress gate | P06/P11 |
| A07 | Addressed within declared policy identity; historical replay not certified | P07/P13 |
| A08–A09 | Addressed for new sealed indexes, structural validation and required-document completeness; legacy warning | P07 |
| A10 | Application-level boundary controls and mocked tests; live SDK/model/network certification remains open | P11 |
| A11 | Addressed: real model-free lexical query/eval CLI | P08 |
| A12 | Addressed as support clarification and synthetic independence; unsupported parser/fusion routes remain unsupported | P09/P10/P14 |

These dispositions close the planned targeted audit, not every possible defect in the repository. P12 adds exact CI skip/xfail inventory; P13 adds fresh sealed run pairs and comparison gates; P14 provides a tested walkthrough and current documentation.

## Preservation and tracked-tree review

Compared P14's complete recursive Git tree with the frozen original inventory: 325 blobs vs 284, 270 Python files, 78 test modules (original 67). 41 added paths, 48 changed original blobs, zero original paths removed. Original baseline manifest (blob `5e58905bcd723ccd3722f945867192be5e9bf10a`), adopted recipe, FIELD-NOTES, PARSING, pyproject and uv.lock are unchanged at blob level. Tracked local working data paths were only empty `index/.gitkeep` and `runs/.gitkeep`; no tracked corpus/source directory, submodule, or obvious binary/credential file extension in that tree. Targeted repository searches for common token prefixes/key headers returned no hits; DATABRICKS_TOKEN appeared as a configuration name. Search indexing and literal scans are not comprehensive secret detection. Neither local untracked data, all Git history, external vendor artifacts nor ownership rights were available for verification. Historical notes and recipe retain aggregate/internal-corpus-derived observations; owner review and permission are needed before external sharing. No real private pattern list was accessed or invented.

## Final release-gate hardening

Previous shell checks could accept example placeholders, skip content types, print matched source lines, and treat grep errors as no match. New check uses the exact committed tree (all blob content and paths), actual in-memory archive, explicit non-placeholder untracked pattern file, clean worktree and pinned HEAD, safe inventory, refusal of symlinks/submodules and working-data paths. Archive content must equal the checked tree. Errors fail closed, matched text is not logged, default creates no distribution file, optional local archive publication is exclusive. Test entry point still runs first; it may require dependency installation. This is not a general secret scanner or authorization decision. Synthetic Git repository tests cover blocked paths, patterns, changed/dirty HEAD, archive mismatch and nonoverwrite; no real archive produced by this audit.

## Readiness decision

- **Private engineering portfolio: ready within verified offline scope.** Strongest evidence is explicit contracts, regression suite, support matrix, executable retrieval/evaluation walkthrough and integrity guards.
- **Public redistribution: HOLD.** Private visibility retained. No declared open-source license; ownership, historical Git content, real corpus-derived patterns and distribution permission require owner review. No live secret-scanning or full archive approval claimed.
- **Production deployment: NOT CERTIFIED.** Real corpus quality, live external model/SDK calls, auth/ACLs, network isolation, DLP, scale, multi-artifact fusion, local full PDF parsing and broader cross-model comparison remain outside verified scope. Seven historical-data skips and one strict fusion xfail retained. Character budgets and rule-based matching are not model-token or semantic guarantees.

No paid API, model download, real customer data, historical benchmark rerun, force push, destructive migration or public release. P15 does not create a release/tag. Keep historical material read-only. User may decide separately whether to prepare a public sanitized distribution.
