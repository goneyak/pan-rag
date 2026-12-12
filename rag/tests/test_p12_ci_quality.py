"""P12 quality gates: real CLI subprocesses and CI outcome classification."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from rag.ci_guard import SKIPS, XFAILS, classify, violations
from rag.paths import PROJECT_ROOT


def report(when, outcome, xfail=False):
    return NS(when=when, passed=outcome == "passed", failed=outcome == "failed",
              skipped=outcome == "skipped", wasxfail="expected" if xfail else None)


@pytest.mark.parametrize("rs,expected", [
    ([report("setup","passed"), report("call","passed"), report("teardown","passed")], "passed"),
    ([report("setup","skipped"), report("teardown","passed")], "skipped"),
    ([report("setup","passed"), report("call","skipped",True), report("teardown","passed")], "xfailed"),
    ([report("setup","passed"), report("call","passed",True), report("teardown","passed")], "xpassed"),
    ([report("setup","passed"), report("call","passed"), report("teardown","failed")], "failed"),
    ([report("setup","passed")], "incomplete"),
])
def test_ci_outcome_classification(rs, expected):
    assert classify(rs) == expected


@pytest.mark.parametrize("collected,outcomes", [
    (["a","b","c"], {"a":"passed","b":"skipped","c":"xfailed"}),
    (["a","b"], {"a":"passed"}),
    (["a","a"], {"a":"passed"}),
    (["a","b"], {"a":"passed","b":"xpassed"}),
    (["a","b"], {"a":"failed","b":"passed"}),
    (["a"], {"a":"skipped"}),
])
def test_ci_rejects_unexpected_or_incomplete_results(collected, outcomes):
    assert violations(collected, outcomes, allowed_skips={"s"}, allowed_xfails={"x"}, min_passed=1)


def test_ci_accepts_exact_inventory():
    outcomes = {"a":"passed","s":"skipped","x":"xfailed"}
    assert violations(list(outcomes), outcomes, allowed_skips={"s"}, allowed_xfails={"x"}, min_passed=1) == []
    assert violations(list(outcomes), outcomes, allowed_skips={"s"}, allowed_xfails={"x"}, min_passed=2)


@pytest.mark.parametrize("label,statuses,code,verdict", [
    ("orchard", [{"id":"F1","status":"approved"}], 0, "PASS"),
    ("quarry", [{"id":"F1","status":"approved"}], 2, "FAIL"),
    ("orchard", None, 3, "NOT_MEASURED"),
    ("orchard", [], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"unrelated","status":"approved"}], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"F1","status":"retired"}], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"F1","status":"reviewed"}], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"F1","status":"typo"}], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"F1","status":"approved"},{"id":"F1","status":"approved"}], 3, "NOT_MEASURED"),
    ("orchard", [{"id":"F1","case_id":"other","status":"approved"}], 3, "NOT_MEASURED"),
    ("orchard", [{"case_id":"F1","status":"approved"}], 0, "PASS"),
])
def test_synthetic_parsing_qa_cli(tmp_path, label, statuses, code, verdict):
    parsed = tmp_path / "parsed.jsonl"
    units = [{"doc_id":"d","page":1,"type":"table",
              "text":f"<table><tr><td>{label}</td><td>731</td></tr></table>"},
             {"doc_id":"d","page":1,"type":"heading","text":"Fixture heading"}]
    parsed.write_text("".join(json.dumps(u)+"\n" for u in units))
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"id":"F1","q":"orchard count","type":"table-lookup",
        "evidence":[{"doc":"d","page":1,"label":"orchard","values":["731"]}]})+"\n")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"structural":{"min_pages":1,"min_elements":2,
       "max_empty_ratio":0.3,"max_duplicate_ratio":0.2},"fidelity":{"min_resolved":1,
       "total_expected":1,"min_case_status":"approved"}}))
    cmd = [sys.executable, str(PROJECT_ROOT / "runners/parsing_qa_run.py"),
           "--parsed", str(parsed), "--fidelity-items", str(items), "--policy", str(policy), "--json"]
    if statuses is not None:
        status = tmp_path / "status.jsonl"
        status.write_text("".join(json.dumps(r)+"\n" for r in statuses))
        cmd += ["--fidelity-status",str(status)]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == code, r.stderr
    result = json.loads(r.stdout)
    assert result["verdict"] == verdict
    assert result["structural"]["verdict"] == "PASS"
    assert result["cases_meet_status"]["ok"] == (code != 3)


def test_ci_default_floor_rejects_loss_of_previously_verified_passing_count():
    """The Dec 12 verified main baseline is 1,062 passes per environment."""
    outcomes = {f"pass-{i}": "passed" for i in range(1062)}
    outcomes.update({node: "skipped" for node in SKIPS})
    outcomes.update({node: "xfailed" for node in XFAILS})
    assert violations(list(outcomes), outcomes) == []
    del outcomes["pass-1061"]
    assert violations(list(outcomes), outcomes) == ["passing test floor violated"]
