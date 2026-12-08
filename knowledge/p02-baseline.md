# P02 — Baseline establishment

This is a pre-change inventory, not a claim that the baseline is correct.

- Baseline main commit: `9813a2314348821be7fe4535feba60459bed63e4`
- Git tree: `569ac84656db4784c54fb0e4475bb2a7751fce91`
- Distribution version: 0.1.0rc0
- Tracked files: 284; Python files: 252; test modules: 67; runner modules: 53.
- [Immutable baseline blob inventory](baseline-v0.1.0rc0.json) records every tracked file's Git blob identifier, mode and size. The parent commit remains the source of truth; the JSON records the original tree, not new audit files.
- The tracked `runs/` and `index/` directories contain only .gitkeep. This does not establish that no historical or local artifacts exist. No historical metrics were rerun, and no customer corpus is accessed.

## Verification protocol

Use GitHub Actions on Python 3.12 and 3.13, Ubuntu 24.04, with uv 0.8.22 and the unchanged project lock. Install core, dev, HTML and PDF extras, verify imports, and run the existing suite with `-ra` so skips and expected failures remain visible. Run the original toy corpus through its existing parsing/normalization/chunking path. This is not a complete retrieval/generation E2E or quality benchmark.

Only dependency installation needs network access. Test and toy execution run in a Linux network namespace with an empty home and a minimal environment; no external model calls, GPU/ML extras, Databricks credentials, or real customer data. If isolation cannot be established, the job fails rather than silently running unrestricted. A clean checkout is used; no test is removed, skipped deliberately, or rewritten to make the baseline pass. Any existing skips/xfails must be reported separately from failures.

CI outcomes and versions are measured from Actions, not inferred from README history. Preserve the baseline manifest, recipes, variants, lockfile, corpus examples and existing source until the next audit identifies targeted fixes. Private visibility remains unchanged.
