# P12 — Offline CI and failure-path coverage

Base `44b821070ce93c5e40cde85fc3bb0473d039898c`. P11 exact-head baseline: 997 passed, 7 skipped, 1 strict xfail. CI remains Python 3.12/3.13, locked dependencies, minimal clean-home environment and Linux network namespace. No added dependency or model download.

## CI quality gate
Opt-in `rag.ci_guard` classifies complete setup/call/teardown outcomes, rejects collection/execution mismatch, duplicate node IDs, unexpected skips, xfails, XPASS, failures, incomplete tests or fewer than 997 passes. The expected exception inventory is exact node IDs, not a numerical allowance. Changes to known exceptions require an explicit audited update. Strict xfail enabled. Reports contain test node IDs/outcomes and observed source line numbers only, not test payloads, traceback text or local absolute paths. GitHub job summary and per-version JSON artifact (14 days) expose evidence even on test failure. Dependency installation and report upload are outside isolated test execution.

Known skipped: six real-corpus Parsing QA tests (historical two lanes, profile and CLI); one historical R4 run recipe comparison. Known xfail: multi-artifact fusion deliberately unimplemented. Not evidence of passing these paths. Original tests unchanged; no new skips. Local test suite without --pan-ci-report remains usable.

## Functional coverage and regressions
P04 matching/evaluator; P05 indexed population; P06 context/generation grounding; P07 artifact/recipe integrity; P08 offline CLI lexical E2E; P09 custom corpora/facets; P10 actual retrieval composition and unsupported combinations; P11 mocked transport security. P12 adds real subprocess-based synthetic Parsing QA exit 0/2/3, status-set identity, retired/unknown/missing/duplicate status and ID aliases, and CI classification/gate regression tests. While exercising the CLI, found it accepted approved statuses for unrelated IDs and treated retired as mature. Now status IDs must match the exact fidelity item set; nonactive or malformed status files cannot authorize a PASS. Existing scoring formulas and policy thresholds remain unchanged.

## Coverage interpretation
Python sys.monitoring records observed line hits by source file during the pytest process, excluding tests themselves. It is not a coverage.py line/branch percentage, not a denominator or minimum line-coverage threshold, and excludes child processes, optional live SDK/ML paths and the separate toy process. Subprocess behavior is validated by explicit E2E assertions. Model quality and real corpus regression remain unmeasured; historical artifacts untouched. CI pending; final head, run and test counts recorded in PR comment. Next P13 after verified merge.
