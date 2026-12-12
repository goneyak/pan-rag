"""Opt-in CI evidence: exact exception inventory, observed line hits, no payloads.

Uses Python 3.12+ sys.monitoring, not third-party coverage tooling. The hit
inventory is descriptive (not a branch coverage percentage or quality metric).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import sysconfig

import pytest

from rag.paths import PROJECT_ROOT

SKIPS = frozenset({
    "rag/tests/test_parsing_qa.py::test_regression_r2_fails_r3_passes[m2026-07-fail]",
    "rag/tests/test_parsing_qa.py::test_regression_r2_fails_r3_passes[m2026-07-r2-pass]",
    "rag/tests/test_parsing_qa.py::test_policy_is_not_in_corpus_profile",
    "rag/tests/test_parsing_qa.py::test_cli_exit_code_is_the_gate[m2026-07-2]",
    "rag/tests/test_parsing_qa.py::test_cli_exit_code_is_the_gate[m2026-07-r2-0]",
    "rag/tests/test_parsing_qa.py::test_cli_without_status_file_is_not_measured",
    "rag/tests/test_resolved_recipe.py::test_adopted_recipe_equals_recorded_r4_run",
})
XFAILS = frozenset({"rag/tests/test_normalize.py::test_fusion_keeps_serial_continuous_across_artifacts"})
# Verified on both Python versions in main CI run 48932907530.
MIN_PASSED = 1062


def violations(collected, outcomes, *, allowed_skips=SKIPS, allowed_xfails=XFAILS,
               min_passed=MIN_PASSED):
    errors = []
    if len(collected) != len(set(collected)):
        errors.append("duplicate collected IDs")
    if set(collected) != set(outcomes):
        errors.append("collection/execution ID mismatch")
    for kind, expected in (("skipped", allowed_skips), ("xfailed", allowed_xfails)):
        actual = {k for k, v in outcomes.items() if v == kind}
        if actual != set(expected):
            errors.append(f"{kind} inventory changed: new={sorted(actual-set(expected))}, missing={sorted(set(expected)-actual)}")
    if any(v not in ("passed", "skipped", "xfailed") for v in outcomes.values()):
        errors.append("failed, unexpected pass or incomplete execution")
    if sum(v == "passed" for v in outcomes.values()) < min_passed:
        errors.append("passing test floor violated")
    return errors


def classify(reports):
    """Classify setup/call/teardown collectively; a teardown failure wins."""
    if any(r.failed for r in reports):
        return "failed"
    if any(r.passed and getattr(r, "wasxfail", None) for r in reports):
        return "xpassed"
    if any(r.skipped and getattr(r, "wasxfail", None) for r in reports):
        return "xfailed"
    if any(r.skipped for r in reports):
        return "skipped"
    if {r.when for r in reports if r.passed} == {"setup", "call", "teardown"}:
        return "passed"
    return "incomplete"


class Evidence:
    def __init__(self, path):
        self.path = Path(path)
        self.collected = []
        self.reports = defaultdict(list)
        self.hits = defaultdict(set)
        self.tool_id = 4

    def pytest_sessionstart(self, session):
        m = sys.monitoring
        m.use_tool_id(self.tool_id, "pan-rag-ci")
        m.register_callback(self.tool_id, m.events.LINE, self.line)
        m.set_events(self.tool_id, m.events.LINE)

    def line(self, code, number):
        filename = code.co_filename
        if filename.startswith(str(PROJECT_ROOT) + "/"):
            name = filename[len(str(PROJECT_ROOT))+1:]
            if name.startswith(("rag/", "runners/")) and not name.startswith("rag/tests/"):
                self.hits[name].add(number)
        return sys.monitoring.DISABLE

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_runtest_logreport(self, report):
        self.reports[report.nodeid].append(report)

    def pytest_sessionfinish(self, session, exitstatus):
        m = sys.monitoring
        m.set_events(self.tool_id, 0)
        m.register_callback(self.tool_id, m.events.LINE, None)
        m.free_tool_id(self.tool_id)
        outcomes = {nodeid: classify(rs) for nodeid, rs in self.reports.items()}
        errors = violations(self.collected, outcomes)
        if exitstatus != 0:
            errors.append(f"pytest exit status {int(exitstatus)}")
        self.path.write_text(json.dumps({
            "schema": "pan-rag-ci-v1", "python": sys.version.split()[0],
            "collected": len(self.collected), "counts": dict(Counter(outcomes.values())),
            "outcomes": dict(sorted(outcomes.items())),
            "violations": errors,
            "observed_lines": {p: sorted(lines) for p, lines in sorted(self.hits.items())},
        }, indent=2), encoding="utf-8")
        if errors and exitstatus == 0:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print("PAN-RAG CI evidence:", dict(Counter(outcomes.values())),
              "observed source files:", len(self.hits), "violations:", errors)


def pytest_addoption(parser):
    parser.addoption("--pan-ci-report", default=None, help="strict offline CI evidence JSON path")


def pytest_configure(config):
    path = config.getoption("--pan-ci-report")
    if path:
        config.pluginmanager.register(Evidence(path), "pan-ci-evidence")
