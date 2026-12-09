"""P14 documented quickstart: real entry points and local links."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from rag.paths import PROJECT_ROOT
from rag.contract.run_evidence import read_evaluation, require_comparable


def test_documented_offline_walkthrough(tmp_path):
    root = PROJECT_ROOT
    example = root / "examples" / "offline-lexical"
    parsed = tmp_path / "parsed"
    recipe = example / "recipe.json"
    gold = example / "golden.jsonl"

    def run(script, *args):
        p = subprocess.run([sys.executable, str(root/"runners"/script), *map(str,args)],
                           cwd=root, text=True, capture_output=True, timeout=30)
        assert p.returncode == 0, p.stdout + p.stderr
        return p.stdout

    run("parse.py", *sorted((example/"docs").glob("*.md")), "--parser", "markdown", "--out", parsed)
    got = run("query.py", "orchard", "--recipe", recipe, "--parsed-dir", parsed)
    assert "#1" in got and "moonpear orchard" in got
    a,b = tmp_path/"a.jsonl", tmp_path/"b.jsonl"
    for out in (a,b):
        run("eval_run.py", "--recipe", recipe, "--parsed-dir", parsed, "--golden", gold,
            "--min-status", "approved", "--pass-at", 5, "--out", out)
    ra,sa = read_evaluation(a)
    rb,sb = read_evaluation(b)
    assert ra == rb and a.read_bytes() == b.read_bytes()
    assert sa["_metrics"]["passed"] == 2
    assert ra["absent"]["failure_stage"] == "not_in_index"
    require_comparable(sa,sb,same_recipe=True)
    assert "A/B observed input match" in run("compare.py",a,b)


def test_current_documentation_local_links_resolve():
    paths = ["README.md", "docs/architecture.md", "docs/operations.md",
             "docs/audit.md", "examples/offline-lexical/README.md"]
    for name in paths:
        p = PROJECT_ROOT/name
        for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
            if "://" in link or link.startswith("#"):
                continue
            assert (p.parent/link.split("#",1)[0]).exists(), (name,link)
